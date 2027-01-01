package org.brain4j.core;

import java.util.List;

import org.junit.jupiter.api.Test;

import org.brain4j.core.layer.impl.LiquidTimeConstant;
import org.brain4j.math.Tensors;
import org.brain4j.math.data.StatesCache;
import org.brain4j.math.tensor.Shape;
import org.brain4j.math.tensor.Tensor;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;

/**
 * Checks the sensitivity of the liquid state to irregular time intervals.
 */
class LiquidGradientTest {

    @Test
    void propagatesThroughAllSolverStepsToTheIntervals() {
        LiquidTimeConstant layer = new LiquidTimeConstant(2, 3, false);
        layer.build(List.of(Shape.of(2, 1), Shape.of(2)));
        layer.param("weights_in").fill(0.7f);
        layer.param("weights_tau").fill(0.3f);
        layer.param("weights_rec").fill(0.2f);
        Tensor signal = Tensors.create(new int[] {1, 2, 1}, 0.4f, 0.7f);
        Tensor intervals = Tensors.create(new int[] {1, 2}, 0.5f, 0.8f).withGrad();

        layer.forward(StatesCache.withTraining(), signal, intervals)[0].backward();
        assertNotNull(intervals.grad());

        float epsilon = 1e-3f;

        for (int i = 0; i < intervals.elements(); i++) {
            Tensor plus = intervals.copy();
            Tensor minus = intervals.copy();
            plus.data()[i] += epsilon;
            minus.data()[i] -= epsilon;
            Tensor high = layer.forward(new StatesCache(), signal, plus)[0];
            Tensor low = layer.forward(new StatesCache(), signal, minus)[0];
            double numerical = (high.sum().data()[0] - low.sum().data()[0]) / (2 * epsilon);
            assertEquals(numerical, intervals.grad().data()[i], 1e-4);
        }
    }
}
