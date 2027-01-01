package org.brain4j.core;

import org.brain4j.core.layer.impl.Dense;
import org.brain4j.core.layer.impl.Dropout;
import org.brain4j.core.layer.impl.LSTM;
import org.brain4j.core.layer.impl.MaxPool2D;
import org.brain4j.core.layer.impl.LayerNorm;
import org.brain4j.core.layer.impl.RMSNorm;
import org.brain4j.core.layer.impl.Reshape;
import org.brain4j.core.layer.impl.Conv2D;
import org.brain4j.core.layer.impl.transformer.Transformer;
import org.brain4j.core.layer.impl.transformer.attention.MaskedMultiHeadAttention;
import org.brain4j.core.layer.impl.transformer.Embedding;
import org.brain4j.core.layer.impl.transformer.PositionalEncoding;
import org.brain4j.core.layer.impl.transformer.attention.MultiHeadAttention;
import org.brain4j.core.layer.impl.utility.Activate;
import org.brain4j.core.layer.impl.utility.SelectInput;
import org.brain4j.core.layer.impl.utility.Slice;
import org.brain4j.core.layer.impl.utility.Squeeze;
import org.brain4j.core.model.Model;
import org.brain4j.core.model.ModelLayout;
import org.brain4j.core.model.impl.Sequential;
import org.brain4j.core.training.Trainer;
import org.brain4j.core.training.TrainingConfig;
import org.brain4j.math.Tensors;
import org.brain4j.math.activation.Activations;
import org.brain4j.math.data.ListDataSource;
import org.brain4j.math.data.Sample;
import org.brain4j.math.commons.Range;
import org.brain4j.math.loss.impl.MeanSquaredError;
import org.brain4j.core.training.optimizer.impl.Adam;
import org.brain4j.math.tensor.Shape;
import org.brain4j.math.tensor.Tensor;
import org.junit.jupiter.api.Test;

import java.util.ArrayList;
import java.util.List;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertDoesNotThrow;

public class TrainingTests {
    
    @Test
    void trainingRunsOnSimpleRegression() {
        ModelLayout layout = ModelLayout.of(Shape.of(2),
            new Dense(1)
        );
        
        Sequential model = layout.compile(42);
        
        List<Sample> samples = new ArrayList<>();
        
        for (int i = 0; i < 8; i++) {
            Tensor input = Tensors.vector(i, i + 1);
            Tensor label = Tensors.vector((i + i + 1));
            samples.add(new Sample(input, label));
        }
        
        ListDataSource data = new ListDataSource(samples, false, 4);
        
        TrainingConfig config = TrainingConfig.of(
            new MeanSquaredError(),
            new Adam(0.01)
        );
        
        Trainer trainer = Trainer.of(model, config);
        
        trainer.fit(data, 1);
        
        Tensor prediction = model.predict(Tensors.vector(1, 2).reshape(1, 2));
        assertArrayEquals(new int[] { 1, 1 }, prediction.shape().dims());
    }
    
    @Test
    void trainingRunsOnConvStack() {
        ModelLayout layout = ModelLayout.of(Shape.of(1, 6, 6),
            new Conv2D(2, 3, 3, 1, Activations.RELU.function()),
            new MaxPool2D(2, 2, 2),
            new Reshape(Shape.of(8)),
            new Dense(3, Activations.LINEAR.function())
        );
        
        Model model = layout.compile(7);
        
        List<Sample> samples = new ArrayList<>();
        
        for (int i = 0; i < 6; i++) {
            Tensor input = Tensors.random(1, 6, 6);
            Tensor label = Tensors.vector(i % 3, (i + 1) % 3, (i + 2) % 3);
            samples.add(new Sample(input, label));
        }
        
        ListDataSource data = new ListDataSource(samples, false, 2);
        
        TrainingConfig config = TrainingConfig.of(
            new MeanSquaredError(),
            new Adam(0.005)
        );
        
        Trainer trainer = Trainer.of(model, config);
        
        trainer.fit(data, 1);
    }
    
    @Test
    void trainingRunsOnUtilityStack() {
        ModelLayout layout = ModelLayout.of(Shape.of(2, 3),
            new Slice(Range.all(), Range.interval(0, 2)),
            new Squeeze(-1),
            new Reshape(Shape.of(4)),
            new Activate(Activations.TANH),
            new Dense(2)
        );
        
        Model model = layout.compile(9);
        
        List<Sample> samples = new ArrayList<>();
        
        for (int i = 0; i < 5; i++) {
            Tensor input = Tensors.random(2, 3);
            Tensor label = Tensors.vector(0.5f, -0.5f);
            samples.add(new Sample(input, label));
        }
        
        ListDataSource data = new ListDataSource(samples, false, 2);
        
        TrainingConfig config = TrainingConfig.of(
            new MeanSquaredError(),
            new Adam(0.01)
        );
        
        Trainer trainer = Trainer.of(model, config);
        
        trainer.fit(data, 1);
    }
    
    @Test
    void trainingRunsOnDualBranchSelect() {
        ModelLayout layout = ModelLayout.of(Shape.of(4),
            new Dense(4),
            new Dense(4),
            new SelectInput(0),
            new Dense(1)
        );
        
        Model model = layout.compile(11);
        
        List<Sample> samples = new ArrayList<>();
        
        for (int i = 0; i < 6; i++) {
            Tensor input = Tensors.vector(i, i + 1, i + 2, i + 3);
            Tensor label = Tensors.vector(1);
            samples.add(new Sample(input, label));
        }
        
        ListDataSource data = new ListDataSource(samples, false, 3);
        
        TrainingConfig config = TrainingConfig.of(
            new MeanSquaredError(),
            new Adam(0.01)
        );
        
        Trainer trainer = Trainer.of(model, config);
        
        assertDoesNotThrow(() -> trainer.fit(data, 1));
    }
    
    @Test
    void trainingRunsOnNormStack() {
        ModelLayout layout = ModelLayout.of(Shape.of(4),
            new Dense(4),
            new LayerNorm(),
            new RMSNorm(),
            new Dense(2)
        );
        
        Model model = layout.compile(13);
        
        List<Sample> samples = new ArrayList<>();
        
        for (int i = 0; i < 6; i++) {
            Tensor input = Tensors.vector(i, i + 1, i + 2, i + 3);
            Tensor label = Tensors.vector(0.25f, -0.25f);
            samples.add(new Sample(input, label));
        }
        
        ListDataSource data = new ListDataSource(samples, false, 2);
        
        TrainingConfig config = TrainingConfig.of(
            new MeanSquaredError(),
            new Adam(0.01)
        );
        
        Trainer trainer = Trainer.of(model, config);
        
        assertDoesNotThrow(() -> trainer.fit(data, 1));
    }
    
    @Test
    void trainingRunsOnTransformerEncoder() {
        ModelLayout layout = ModelLayout.of(Shape.of(3, 4),
            new Transformer.Encoder(4, 2, 0.0),
            new Dense(2)
        );
        
        Model model = layout.compile(21);
        
        List<Sample> samples = new ArrayList<>();
        
        for (int i = 0; i < 4; i++) {
            Tensor input = Tensors.random(3, 4);
            Tensor label = Tensors.random(3, 2);
            samples.add(new Sample(input, label));
        }
        
        ListDataSource data = new ListDataSource(samples, false, 2);
        
        TrainingConfig config = TrainingConfig.of(
            new MeanSquaredError(),
            new Adam(0.001)
        );
        
        Trainer trainer = Trainer.of(model, config);
        
        assertDoesNotThrow(() -> trainer.fit(data, 1));
    }
    
    @Test
    void trainingRunsOnTransformerDecoder() {
        ModelLayout layout = ModelLayout.of(Shape.of(3, 4),
            new Transformer.Decoder(4, 2, 0.0),
            new Dense(2)
        );
        
        Model model = layout.compile(23);
        
        List<Sample> samples = new ArrayList<>();
        
        for (int i = 0; i < 4; i++) {
            Tensor input = Tensors.random(3, 4);
            Tensor label = Tensors.random(3, 2);
            samples.add(new Sample(input, label));
        }
        
        ListDataSource data = new ListDataSource(samples, false, 2);
        
        TrainingConfig config = TrainingConfig.of(
            new MeanSquaredError(),
            new Adam(0.001)
        );
        
        Trainer trainer = Trainer.of(model, config);
        
        assertDoesNotThrow(() -> trainer.fit(data, 1));
    }
    
    @Test
    void trainingRunsOnEmbeddingAndPositional() {
        ModelLayout layout = ModelLayout.of(Shape.of(5),
            new Embedding(10, 4),
            new PositionalEncoding(32, 4),
            new Dense(3)
        );
        
        Model model = layout.compile(31);
        
        List<Sample> samples = new ArrayList<>();
        
        for (int i = 0; i < 4; i++) {
            Tensor input = Tensors.create(Shape.of(5), 0, 1, 2, 3, 4);
            Tensor label = Tensors.random(5, 3);
            samples.add(new Sample(input, label));
        }
        
        ListDataSource data = new ListDataSource(samples, false, 2);
        
        TrainingConfig config = TrainingConfig.of(
            new MeanSquaredError(),
            new Adam(0.001)
        );
        
        Trainer trainer = Trainer.of(model, config);
        
        assertDoesNotThrow(() -> trainer.fit(data, 1));
    }
    
    @Test
    void trainingRunsOnLstm() {
        ModelLayout layout = ModelLayout.of(Shape.of(3, 4),
            new LSTM(5, true),
            new Dense(2)
        );
        
        Model model = layout.compile(51);
        
        List<Sample> samples = new ArrayList<>();
        
        for (int i = 0; i < 4; i++) {
            Tensor input = Tensors.random(3, 4);
            Tensor label = Tensors.random(3, 2);
            samples.add(new Sample(input, label));
        }
        
        ListDataSource data = new ListDataSource(samples, false, 2);
        
        TrainingConfig config = TrainingConfig.of(
            new MeanSquaredError(),
            new Adam(0.001)
        );
        
        Trainer trainer = Trainer.of(model, config);
        
        assertDoesNotThrow(() -> trainer.fit(data, 1));
    }
    
    @Test
    void trainingRunsOnAttentionBlock() {
        ModelLayout layout = ModelLayout.of(Shape.of(3, 4),
            new MultiHeadAttention(2, 4),
            new Dense(2)
        );
        
        Model model = layout.compile(61);
        
        List<Sample> samples = new ArrayList<>();
        
        for (int i = 0; i < 4; i++) {
            Tensor input = Tensors.random(3, 4);
            Tensor label = Tensors.random(3, 2);
            samples.add(new Sample(input, label));
        }
        
        ListDataSource data = new ListDataSource(samples, false, 2);
        
        TrainingConfig config = TrainingConfig.of(
            new MeanSquaredError(),
            new Adam(0.001)
        );
        
        Trainer trainer = Trainer.of(model, config);
        
        assertDoesNotThrow(() -> trainer.fit(data, 1));
    }
    
    @Test
    void trainingRunsOnMaskedAttentionBlock() {
        ModelLayout layout = ModelLayout.of(Shape.of(3, 4),
            new MaskedMultiHeadAttention(2, 4),
            new Dense(2)
        );
        
        Model model = layout.compile(71);
        
        List<Sample> samples = new ArrayList<>();
        
        for (int i = 0; i < 4; i++) {
            Tensor input = Tensors.random(3, 4);
            Tensor label = Tensors.random(3, 2);
            samples.add(new Sample(input, label));
        }
        
        ListDataSource data = new ListDataSource(samples, false, 2);
        
        TrainingConfig config = TrainingConfig.of(
            new MeanSquaredError(),
            new Adam(0.001)
        );
        
        Trainer trainer = Trainer.of(model, config);
        
        assertDoesNotThrow(() -> trainer.fit(data, 1));
    }
    
    @Test
    void trainingRunsOnDropoutAndActivation() {
        ModelLayout layout = ModelLayout.of(Shape.of(4),
            new Dense(4),
            new Dropout(0.2),
            new Activate(Activations.RELU),
            new Dense(1)
        );
        
        Model model = layout.compile(41);
        
        List<Sample> samples = new ArrayList<>();
        
        for (int i = 0; i < 6; i++) {
            Tensor input = Tensors.random(4);
            Tensor label = Tensors.vector(0.1f);
            samples.add(new Sample(input, label));
        }
        
        ListDataSource data = new ListDataSource(samples, false, 3);
        
        TrainingConfig config = TrainingConfig.of(
            new MeanSquaredError(),
            new Adam(0.005)
        );
        
        Trainer trainer = Trainer.of(model, config);
        
        assertDoesNotThrow(() -> trainer.fit(data, 1));
    }
}
