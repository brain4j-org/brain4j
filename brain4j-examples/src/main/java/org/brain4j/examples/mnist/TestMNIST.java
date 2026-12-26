package org.brain4j.examples.mnist;

import org.brain4j.core.layer.impl.DenseLayer;
import org.brain4j.core.model.ModelLayout;
import org.brain4j.core.model.impl.Sequential;
import org.brain4j.core.training.Trainer;
import org.brain4j.core.training.TrainingConfig;
import org.brain4j.core.training.optimizer.impl.AdamW;
import org.brain4j.core.training.wrappers.EvaluationResult;
import org.brain4j.datasets.Datasets;
import org.brain4j.datasets.api.Dataset;
import org.brain4j.examples.ExampleDevice;
import org.brain4j.math.activation.impl.ReLU;
import org.brain4j.math.activation.impl.Softmax;
import org.brain4j.math.data.ListDataSource;
import org.brain4j.math.gpu.device.Device;
import org.brain4j.math.loss.impl.CrossEntropy;
import org.brain4j.math.tensor.Shape;

/**
 * Trains a dense classifier on MNIST and evaluates it on held-out digits.
 */
public class TestMNIST {

    private static final int BATCH_SIZE = 128;
    private static final int EPOCHS = 5;

    /**
     * Runs the example on the CPU or on the first GPU with {@code --gpu}.
     */
    public static void main(String[] args) {
        try (ExampleDevice target = ExampleDevice.open(args)) {
            train(target.device());
        }
    }

    private static void train(Device device) {
        System.out.println("Loading MNIST from ylecun/mnist...");
        Dataset dataset = Datasets.mnist(true, BATCH_SIZE, 0.8);
        ListDataSource train = dataset.train();
        ListDataSource test = dataset.test();

        int images = train.size() + test.size();

        if (images != 70_000) {
            throw new IllegalStateException("Expected 70,000 MNIST images but loaded " + images + ".");
        }

        ModelLayout layout = ModelLayout.stack(Shape.of(28 * 28))
            .add(new DenseLayer(128, new ReLU()))
            .add(new DenseLayer(64, new ReLU()))
            .add(new DenseLayer(10, new Softmax()))
            .build();

        Sequential model = layout.compile(42);

        if (device != null) {
            model = model.to(device);
            train = train.to(device);
            test = test.to(device);
        }

        model.summary();
        System.out.printf("Training on %,d images for %d epochs.%n", train.size(), EPOCHS);

        CrossEntropy loss = new CrossEntropy();
        TrainingConfig config = TrainingConfig.of(loss, new AdamW(0.001));
        Trainer.of(model, config).fit(train, EPOCHS);

        EvaluationResult result = model.evaluate(test, loss);
        System.out.printf("%nTest accuracy %.2f%% (%,d/%,d), loss %.4f%n",
            100 * result.accuracy(), result.totalCorrect(), test.size(), result.loss());
    }
}
