/*
 * Copyright OpenSearch Contributors
 * SPDX-License-Identifier: Apache-2.0
 */

package org.opensearch.knn.index.query.scorers;

import org.apache.lucene.search.DocAndFloatFeatureBuffer;
import org.apache.lucene.search.DocIdSetIterator;
import org.apache.lucene.search.VectorScorer;
import org.apache.lucene.util.BitSet;
import org.opensearch.common.Nullable;

import java.io.IOException;

/**
 * A {@link VectorScorer} decorator for nested (parent-child) document structures that groups
 * child documents by their parent and yields only the highest-scoring child per parent.
 *
 * <p>This is adapted from Lucene's {@code DiversifyingChildrenVectorScorer} inner class in
 * {@code DiversifyingChildrenFloatKnnVectorQuery}, re-implemented as a standalone {@link VectorScorer}
 * so it can be used in OpenSearch's exact search path.
 *
 * <p>It scores the children through the child scorer's {@link VectorScorer.Bulk} view, so a scorer that prefetches
 * in {@code bulkScore} prefetches a group's vectors before reading them. Of that view it requires that a non-empty
 * batch ascends in doc id above the last doc consumed, and that an empty batch means no child is left below the bound.
 *
 * <h2>Document Layout</h2>
 * <p>Lucene block-joins store parent and child documents in contiguous doc-id ranges:
 * <pre>
 *   [child_0, child_1, ..., child_n, PARENT, child_0, child_1, ..., child_m, PARENT, ...]
 * </pre>
 * The {@code parentBitSet} identifies which doc ids are parents. Every doc id between two
 * consecutive parent bits is a child of the later parent.
 *
 * <h2>Iteration Behavior</h2>
 * <p>Each call to {@link #iterator()}'s {@code nextDoc()} advances through one parent group:
 * <ol>
 *   <li>Finds the next child document (respecting the optional filter).</li>
 *   <li>Determines the parent for that child via {@code parentBitSet.nextSetBit()}.</li>
 *   <li>Scores the children belonging to that parent in batches from the bulk view, each refill bounded by the parent.</li>
 *   <li>Returns the doc id of the best-scoring child; {@link #score()} returns its score.</li>
 * </ol>
 *
 * <h2>Filtered vs Unfiltered</h2>
 * <ul>
 *   <li><b>Unfiltered</b> ({@code filterIdsIterator == null}): every vector document is
 *       considered. The bulk view iterates the underlying vector iterator directly.</li>
 *   <li><b>Filtered</b>: the bulk view intersects the {@code filterIdsIterator} with the vector
 *       iterator, so it scores only doc ids present in both.</li>
 * </ul>
 *
 * <h2>Example</h2>
 * <p>Given children [0,1,2,3,4] → parent 5, children [6,7,8] → parent 9, child [10] → parent 11,
 * and a filter that excludes children 2 and 7:
 * <pre>
 *   Accepted children: {0, 1, 3, 4, 6, 8, 10}
 *
 *   nextDoc() → bestChild=1  (best of {0,1,3,4} under parent 5)
 *   nextDoc() → bestChild=6  (best of {6,8} under parent 9)
 *   nextDoc() → bestChild=10 (only child under parent 11)
 *   nextDoc() → NO_MORE_DOCS
 * </pre>
 *
 * @see org.apache.lucene.search.VectorScorer
 * @see org.apache.lucene.search.join.DiversifyingChildrenFloatKnnVectorQuery
 */
class NestedBestChildVectorScorer implements VectorScorer {
    private final DocAndFloatFeatureBuffer buffer = new DocAndFloatFeatureBuffer();
    private final VectorScorer.Bulk bulkScorer;
    private final BitSet parentBitSet;
    private final DocIdSetIterator iterator;
    private final long cost;

    private int currentBatchIdx = 0;
    private int bestChild = -1;
    private float currentScore = Float.NEGATIVE_INFINITY;

    /**
     * Creates a scorer that finds the best-scoring child per parent, optionally restricted to a
     * subset of accepted children.
     *
     * <p>When {@code filterIdsIterator} is {@code null} (unfiltered), the scorer's own
     * vector iterator is used to drive child iteration, matching the behavior of Lucene's
     * {@code DiversifyingChildrenVectorScorer} but without requiring a separate filter iterator.
     * The bulk view built here owns both iterators from then on.
     *
     * @param filterIdsIterator iterator over the accepted child doc ids (i.e. children that
     *                                 pass the filter). Pass {@code null} for the unfiltered case
     *                                 where all vector documents are considered.
     * @param parentBitSet             a {@link BitSet} with bits set at every parent doc id.
     *                                 Used to determine parent boundaries for grouping children.
     * @param childrenVectorScorer             the underlying scorer that computes similarity scores for
     *                                 individual child documents against the query vector.
     * @throws IOException if the child scorer cannot build its bulk view
     */
    NestedBestChildVectorScorer(
        @Nullable final DocIdSetIterator filterIdsIterator,
        final BitSet parentBitSet,
        final VectorScorer childrenVectorScorer
    ) throws IOException {
        this.parentBitSet = parentBitSet;
        // Taken before the bulk view is built, which keeps its conjunction private. A conjunction costs the least of its inputs.
        final long vectorCost = childrenVectorScorer.iterator().cost();
        this.cost = filterIdsIterator == null ? vectorCost : Math.min(filterIdsIterator.cost(), vectorCost);
        this.bulkScorer = childrenVectorScorer.bulk(filterIdsIterator);
        this.iterator = createIterator();
    }

    /**
     * Returns the score of the best-scoring child for the current parent group.
     * Only valid after a successful call to {@code iterator().nextDoc()}.
     */
    @Override
    public float score() throws IOException {
        return currentScore;
    }

    /**
     * Returns a {@link DocIdSetIterator} whose {@code nextDoc()} yields the doc id of the
     * best-scoring child for each successive parent. The same instance is returned on every call.
     */
    @Override
    public DocIdSetIterator iterator() {
        return iterator;
    }

    /**
     * Returns the position in {@link #buffer} of the next scored child below {@code upTo}, exclusive, and moves past
     * it, refilling the batch when it is spent. Returns -1 when there is no such child.
     */
    private int nextChildBelow(final int upTo) throws IOException {
        if (currentBatchIdx >= buffer.size) {
            fillBuffer(upTo);
            if (buffer.size == 0) {
                return -1;
            }
        }
        if (buffer.docs[currentBatchIdx] >= upTo) {
            // It belongs to a later group, so it stays in the buffer for the next call.
            return -1;
        }
        return currentBatchIdx++;
    }

    /**
     * Fills {@link #buffer} with the next batch of scored children below {@code upTo}, exclusive. An empty batch
     * means no child is left below {@code upTo}, which must be positive.
     */
    private void fillBuffer(final int upTo) throws IOException {
        try {
            // The filter is already inside the bulk view's iterator, so there is no accept-docs set to apply.
            bulkScorer.nextDocsAndScores(upTo, null, buffer);
        } catch (IOException | RuntimeException failure) {
            // A failed batch can leave the buffer half written, with ordinals in place of doc ids in Lucene's sparse
            // view, so the scorer ends here and drops the batch.
            buffer.size = 0;
            bestChild = DocIdSetIterator.NO_MORE_DOCS;
            currentScore = Float.NEGATIVE_INFINITY;
            throw failure;
        }
        currentBatchIdx = 0;
    }

    /**
     * Creates a {@link DocIdSetIterator} that groups children by parent and yields the
     * best-scoring child per parent. Each {@code nextDoc()} call advances through one
     * parent group and returns the doc id of the highest-scoring child within that group.
     */
    private DocIdSetIterator createIterator() {
        return new DocIdSetIterator() {
            @Override
            public int docID() {
                return bestChild;
            }

            @Override
            public int nextDoc() throws IOException {
                if (bestChild == NO_MORE_DOCS) {
                    return NO_MORE_DOCS;
                }
                // Unbounded, so one batch can cover several groups and the child scorer prefetches them together.
                int i = nextChildBelow(NO_MORE_DOCS);
                if (i == -1) {
                    return bestChild = NO_MORE_DOCS;
                }
                final int firstChild = buffer.docs[i];
                final int currentParent = parentBitSet.nextSetBit(firstChild);
                // A group whose children all score negative infinity or NaN still yields a child of its own.
                bestChild = firstChild;
                currentScore = Float.NEGATIVE_INFINITY;
                do {
                    if (buffer.features[i] > currentScore) {
                        bestChild = buffer.docs[i];
                        currentScore = buffer.features[i];
                    }
                    // A doc with a parent bit is its own group. Nested mappings put vectors on children only, so this is
                    // defensive, and it keeps doc 0 from asking for a bound of 0.
                } while (currentParent != firstChild && (i = nextChildBelow(currentParent)) != -1);
                return bestChild;
            }

            /**
             * Not supported. This iterator returns the best-scoring child per parent group,
             * which requires evaluating <em>all</em> children within a group. Advancing to an
             * arbitrary target could land in the middle of a parent group, making it impossible
             * to consider earlier (potentially higher-scoring) children without backtracking
             * — violating the forward-only iterator contract.
             */
            @Override
            public int advance(int target) {
                throw new UnsupportedOperationException();
            }

            @Override
            public long cost() {
                return cost;
            }
        };
    }
}
