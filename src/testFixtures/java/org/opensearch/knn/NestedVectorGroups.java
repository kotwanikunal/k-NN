/*
 * Copyright OpenSearch Contributors
 * SPDX-License-Identifier: Apache-2.0
 */

package org.opensearch.knn;

import java.io.IOException;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Map;
import java.util.function.BiFunction;
import java.util.function.IntToDoubleFunction;

import static org.junit.Assert.assertEquals;

/** Parent groups of nested vectors with a planned best child per parent, for nested exact search tests. */
public final class NestedVectorGroups {
    public static final String TAG_FIELD = "tag";
    public static final int DIMENSION = 8;
    public static final int BINARY_DIMENSION = 32;
    public static final int NO_GRAPH_THRESHOLD = 100000;

    // Child count, the offset that must win, and the offset that carries no vector (-1 for none).
    private static final int[][] GROUPS = { { 1, 0, -1 }, { 3, 0, -1 }, { 4, 3, -1 }, { 5, 2, 0 }, { 0, -1, -1 }, { 6, 1, 5 } };
    private static final float FLOAT_QUERY_VALUE = 3.0f;
    private static final byte BYTE_QUERY_VALUE = 100;

    private NestedVectorGroups() {}

    public static int count() {
        return GROUPS.length;
    }

    public static int childCount(final int group) {
        return GROUPS[group][0];
    }

    public static int bestOffset(final int group) {
        return GROUPS[group][1];
    }

    public static boolean hasVector(final int group, final int offset) {
        return offset != GROUPS[group][2];
    }

    public static List<Integer> scoringGroups() {
        final List<Integer> groups = new ArrayList<>();
        for (int group = 0; group < GROUPS.length; group++) {
            if (childCount(group) > 0) {
                groups.add(group);
            }
        }
        return groups;
    }

    /** Each group's winner scores below the previous group's, so this is the order the parents come back in. */
    public static List<String> expectedParentOrder() {
        final List<String> ids = new ArrayList<>();
        for (final int group : scoringGroups()) {
            ids.add("p" + group);
        }
        return ids;
    }

    /** Asserts the parents and their order, and each parent's score against its planned winner's. */
    public static void assertBestChildPerParent(
        final String what,
        final List<String> ids,
        final List<Double> scores,
        final IntToDoubleFunction expectedScore
    ) {
        assertEquals(what + ": the parents and their order", expectedParentOrder(), ids);
        final List<Integer> groups = scoringGroups();
        for (int i = 0; i < groups.size(); i++) {
            final double expected = expectedScore.applyAsDouble(groups.get(i));
            assertEquals(what + ": score of p" + groups.get(i), expected, scores.get(i), 1.0e-5 * Math.max(1.0, expected));
        }
    }

    /** Every child carries the tag, and the vector unless the plan says it has none, as in a sparse nested field. */
    public static String document(
        final String nestedField,
        final String vectorField,
        final int group,
        final BiFunction<Integer, Integer, Object[]> vectorOf
    ) throws IOException {
        final NestedKnnDocBuilder builder = NestedKnnDocBuilder.create(nestedField);
        for (int offset = 0; offset < childCount(group); offset++) {
            if (hasVector(group, offset)) {
                builder.addVectorWithMetadata(vectorField, vectorOf.apply(group, offset), TAG_FIELD, "t" + offset);
            } else {
                builder.addMetadata(Map.of(TAG_FIELD, "t" + offset));
            }
        }
        return builder.build();
    }

    public static float[] floatQuery() {
        final float[] query = new float[DIMENSION];
        Arrays.fill(query, FLOAT_QUERY_VALUE);
        return query;
    }

    // The winner is the query with one coordinate pulled in further per group, and the other children alternate sign.
    public static float[] floatChild(final int group, final int offset) {
        final float[] vector = floatQuery();
        if (offset == bestOffset(group)) {
            vector[0] = FLOAT_QUERY_VALUE * (0.7f - 0.05f * group);
            return vector;
        }
        for (int i = 0; i < DIMENSION; i++) {
            final float magnitude = 0.5f + ((group * 31 + offset * 7 + i) % 13) / 12.0f;
            vector[i] = FLOAT_QUERY_VALUE * magnitude * ((i % 2 == (offset % 2)) ? 1.0f : -1.0f);
        }
        return vector;
    }

    public static float[] halfFloatQuery() {
        return roundToFp16(floatQuery());
    }

    public static float[] halfFloatChild(final int group, final int offset) {
        return roundToFp16(floatChild(group, offset));
    }

    public static byte[] byteQuery() {
        final byte[] query = new byte[DIMENSION];
        Arrays.fill(query, BYTE_QUERY_VALUE);
        return query;
    }

    public static byte[] byteChild(final int group, final int offset) {
        final byte[] vector = byteQuery();
        if (offset == bestOffset(group)) {
            vector[0] = (byte) (BYTE_QUERY_VALUE - 2 * (group + 1));
            return vector;
        }
        for (int i = 0; i < DIMENSION; i++) {
            final int magnitude = 60 + ((group * 7 + offset * 3 + i) % 30);
            vector[i] = (byte) ((i % 2 == (offset % 2)) ? magnitude : -magnitude);
        }
        return vector;
    }

    public static byte[] binaryQuery() {
        return new byte[BINARY_DIMENSION / Byte.SIZE];
    }

    // The winner differs from the all-zero query in one more bit per group, and the other children set half their bits.
    public static byte[] binaryChild(final int group, final int offset) {
        final byte[] vector = binaryQuery();
        if (offset == bestOffset(group)) {
            for (int bit = 0; bit <= group; bit++) {
                vector[bit / Byte.SIZE] |= (byte) (1 << (bit % Byte.SIZE));
            }
            return vector;
        }
        for (int i = 0; i < vector.length; i++) {
            vector[i] = (byte) (0b10101010 ^ ((group + offset + i) % 2));
        }
        return vector;
    }

    public static Object[] box(final float[] vector) {
        final Float[] boxed = new Float[vector.length];
        for (int i = 0; i < vector.length; i++) {
            boxed[i] = vector[i];
        }
        return boxed;
    }

    public static Object[] box(final byte[] vector) {
        final Integer[] boxed = new Integer[vector.length];
        for (int i = 0; i < vector.length; i++) {
            boxed[i] = (int) vector[i];
        }
        return boxed;
    }

    private static float[] roundToFp16(final float[] vector) {
        final float[] rounded = new float[vector.length];
        for (int i = 0; i < vector.length; i++) {
            rounded[i] = Float.float16ToFloat(Float.floatToFloat16(vector[i]));
        }
        return rounded;
    }
}
