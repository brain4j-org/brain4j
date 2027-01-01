package org.brain4j.core;

import java.util.List;

import org.brain4j.core.layer.impl.Concat;
import org.brain4j.core.layer.impl.Conv2D;
import org.brain4j.core.layer.impl.Dense;
import org.brain4j.core.layer.impl.LSTM;
import org.brain4j.core.layer.impl.LiquidTimeConstant;
import org.brain4j.core.layer.impl.MaxPool2D;
import org.brain4j.core.layer.impl.LayerNorm;
import org.brain4j.core.layer.impl.Reshape;
import org.brain4j.math.Tensors;
import org.brain4j.math.tensor.Shape;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

class LayerShapeValidationTest {
    @Test
    void densePreservesAllSampleAxes() {
        assertArrayEquals(new int[] {2, 3, 7}, new Dense(7)
            .inferOutputShapes(List.of(Shape.of(2, 3, 4))).getFirst().dims());
        assertThrows(IllegalArgumentException.class,
            () -> new Dense(7).inferOutputShapes(List.of(Shape.of())));
    }

    @Test
    void concatUsesConfiguredRuntimeAxisAndChecksDimensions() {
        Concat concat = new Concat(1);
        assertArrayEquals(new int[] {6, 3}, concat.inferOutputShapes(
            List.of(Shape.of(2, 3), Shape.of(4, 3))).getFirst().dims());
        assertThrows(IllegalArgumentException.class,
            () -> concat.inferOutputShapes(List.of(Shape.of(2, 3), Shape.of(4, 5))));
        assertThrows(IllegalArgumentException.class, () -> concat.inferOutputShapes(List.of()));
        assertArrayEquals(new int[] {2, 3}, new Concat(0).inferOutputShapes(
            List.of(Shape.of(2, 3), Shape.of(2, 3))).getFirst().dims());
    }

    @Test
    void runtimeRanksIncludeBatchAxis() {
        assertThrows(IllegalArgumentException.class, () -> new Conv2D(2, 2, 2).forward(null, Tensors.zeros(2, 3, 4)));
        assertThrows(IllegalArgumentException.class, () -> new MaxPool2D(1, 2, 2).forward(null, Tensors.zeros(2, 3, 4)));
        assertThrows(IllegalArgumentException.class, () -> new LSTM(2, true).forward(null, Tensors.zeros(2, 3)));
        assertThrows(IllegalArgumentException.class, () -> new LayerNorm().forward(null, Tensors.zeros(3)));
        assertThrows(IllegalArgumentException.class, () -> new Reshape(Shape.of(2, 2)).forward(null, Tensors.zeros(2, 3)));
    }

    @Test
    void liquidChecksDeltasShape() {
        LiquidTimeConstant layer = new LiquidTimeConstant(4);
        assertThrows(IllegalArgumentException.class, () -> layer.inferOutputShapes(
            List.of(Shape.of(3, 2), Shape.of(4))));
        assertThrows(IllegalArgumentException.class, () -> layer.forward(null,
            Tensors.zeros(2, 3, 2), Tensors.zeros(2, 4)));
    }
}
