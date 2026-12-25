package org.brain4j.core;

import java.util.List;

import org.brain4j.core.layer.impl.ConcatLayer;
import org.brain4j.core.layer.impl.ConvLayer;
import org.brain4j.core.layer.impl.DenseLayer;
import org.brain4j.core.layer.impl.LSTMLayer;
import org.brain4j.core.layer.impl.LiquidLayer;
import org.brain4j.core.layer.impl.MaxPoolLayer;
import org.brain4j.core.layer.impl.NormLayer;
import org.brain4j.core.layer.impl.ReshapeLayer;
import org.brain4j.math.Tensors;
import org.brain4j.math.tensor.Shape;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

class LayerShapeValidationTest {
    @Test
    void densePreservesAllSampleAxes() {
        assertArrayEquals(new int[] {2, 3, 7}, new DenseLayer(7)
            .inferOutputShapes(List.of(Shape.of(2, 3, 4))).getFirst().dims());
        assertThrows(IllegalArgumentException.class,
            () -> new DenseLayer(7).inferOutputShapes(List.of(Shape.of())));
    }

    @Test
    void concatUsesConfiguredRuntimeAxisAndChecksDimensions() {
        ConcatLayer concat = new ConcatLayer(1);
        assertArrayEquals(new int[] {6, 3}, concat.inferOutputShapes(
            List.of(Shape.of(2, 3), Shape.of(4, 3))).getFirst().dims());
        assertThrows(IllegalArgumentException.class,
            () -> concat.inferOutputShapes(List.of(Shape.of(2, 3), Shape.of(4, 5))));
        assertThrows(IllegalArgumentException.class, () -> concat.inferOutputShapes(List.of()));
        assertArrayEquals(new int[] {2, 3}, new ConcatLayer(0).inferOutputShapes(
            List.of(Shape.of(2, 3), Shape.of(2, 3))).getFirst().dims());
    }

    @Test
    void runtimeRanksIncludeBatchAxis() {
        assertThrows(IllegalArgumentException.class, () -> new ConvLayer(2, 2, 2).forward(null, Tensors.zeros(2, 3, 4)));
        assertThrows(IllegalArgumentException.class, () -> new MaxPoolLayer(1, 2, 2).forward(null, Tensors.zeros(2, 3, 4)));
        assertThrows(IllegalArgumentException.class, () -> new LSTMLayer(2, true).forward(null, Tensors.zeros(2, 3)));
        assertThrows(IllegalArgumentException.class, () -> new NormLayer().forward(null, Tensors.zeros(3)));
        assertThrows(IllegalArgumentException.class, () -> new ReshapeLayer(Shape.of(2, 2)).forward(null, Tensors.zeros(2, 3)));
    }

    @Test
    void liquidChecksDeltasShape() {
        LiquidLayer layer = new LiquidLayer(4);
        assertThrows(IllegalArgumentException.class, () -> layer.inferOutputShapes(
            List.of(Shape.of(3, 2), Shape.of(4))));
        assertThrows(IllegalArgumentException.class, () -> layer.forward(null,
            Tensors.zeros(2, 3, 2), Tensors.zeros(2, 4)));
    }
}
