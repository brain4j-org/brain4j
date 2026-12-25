package org.brain4j.core;

import java.util.Arrays;
import java.util.List;

import org.junit.jupiter.api.Test;

import org.brain4j.core.layer.impl.DenseLayer;
import org.brain4j.core.layer.impl.transformer.EmbeddingLayer;
import org.brain4j.core.layer.impl.transformer.Transformer;
import org.brain4j.core.model.Model;
import org.brain4j.core.model.ModelLayout;
import org.brain4j.core.training.Trainer;
import org.brain4j.core.training.TrainingConfig;
import org.brain4j.core.training.optimizer.impl.Adam;
import org.brain4j.math.Tensors;
import org.brain4j.math.activation.impl.Softmax;
import org.brain4j.math.data.ListDataSource;
import org.brain4j.math.data.Sample;
import org.brain4j.math.loss.impl.CrossEntropy;
import org.brain4j.math.tensor.Shape;
import org.brain4j.math.tensor.Tensor;

import static org.junit.jupiter.api.Assertions.assertFalse;

/** Checks that gradients pass through both the classifier and causal attention. */
class DecoderTrainingTest {

    @Test
    void crossEntropyUpdatesTokenEmbeddings() {
        Model model = ModelLayout.of(Shape.of(3),
            new EmbeddingLayer(4, 8),
            new Transformer.Decoder(8, 2, 0.0),
            new DenseLayer(4, new Softmax())
        ).compile(42);

        Tensor weights = model.layers().getFirst().param("weights");
        float[] initial = weights.copy().data();
        Tensor target = Tensors.zeros(3, 4).set(1, 0, 1).set(1, 1, 2).set(1, 2, 3);
        Sample sample = new Sample(Tensors.vector(0, 1, 2), target);
        Trainer trainer = Trainer.of(model, TrainingConfig.of(new CrossEntropy(), new Adam(0.001)));

        trainer.fit(new ListDataSource(List.of(sample), false, 1), 1);

        assertFalse(Arrays.equals(initial, weights.data()));
    }
}
