package org.brain4j.core;

import java.util.Map;

import org.brain4j.core.training.wrappers.EvaluationResult;
import org.brain4j.math.Tensors;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;

class EvaluationResultTest {

    @Test
    void averagesPerClassF1OnGideonConfusionMatrix() {
        EvaluationResult result = new EvaluationResult(0.0, 2, Map.of(
            0, Tensors.vector(159, 54),
            1, Tensors.vector(104, 680)
        ));

        assertEquals((318.0 / 476 + 1360.0 / 1518) / 2, result.f1Score(), 1e-12);
        assertEquals((159.0 / 263 + 680.0 / 734) / 2, result.precision(), 1e-12);
        assertEquals((159.0 / 213 + 680.0 / 784) / 2, result.recall(), 1e-12);
    }

    @Test
    void countsAnAbsentClassAsZero() {
        EvaluationResult result = new EvaluationResult(0.0, 2, Map.of(
            0, Tensors.vector(8, 0),
            1, Tensors.vector(0, 0)
        ));

        assertEquals(0.5, result.f1Score());
    }
}
