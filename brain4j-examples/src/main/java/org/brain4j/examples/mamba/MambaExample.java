package org.brain4j.examples.mamba;

import java.util.Arrays;
import java.util.List;
import java.util.Locale;
import java.util.Random;

import org.brain4j.core.layer.impl.Dense;
import org.brain4j.core.layer.impl.mamba.Mamba1;
import org.brain4j.core.layer.impl.mamba.Mamba2;
import org.brain4j.core.layer.impl.mamba.Mamba3;
import org.brain4j.core.layer.impl.mamba.MambaLayer;
import org.brain4j.core.layer.impl.transformer.Embedding;
import org.brain4j.core.model.ModelLayout;
import org.brain4j.core.model.impl.Sequential;
import org.brain4j.core.training.Trainer;
import org.brain4j.core.training.TrainingConfig;
import org.brain4j.core.training.optimizer.impl.Adam;
import org.brain4j.examples.ExampleDevice;
import org.brain4j.math.Tensors;
import org.brain4j.math.gpu.device.Device;
import org.brain4j.math.activation.impl.Softmax;
import org.brain4j.math.commons.Batch;
import org.brain4j.math.data.StatesCache;
import org.brain4j.math.loss.impl.CrossEntropy;
import org.brain4j.math.tensor.Shape;
import org.brain4j.math.tensor.Tensor;

import static org.brain4j.math.commons.Range.all;
import static org.brain4j.math.commons.Range.point;

/**
 * Trains Mamba mixers to recall the previous symbol in synthetic sequences.
 * Compares full-sequence predictions with predictions made using a decoding cache.
 */
public final class MambaExample {
    static final int SYMBOLS = 4, LENGTH = 16, WIDTH = 16, BATCH = 8;
    static final int STEPS = 128;

    private static final String USAGE = """
        Usage: MambaExample [--gpu] [--model=1|2|3|3-siso|3-mimo|all]
        Runs all mixers on CPU by default. Model 3 runs both rank 1 (SISO) and rank 2 (MIMO).
        GPU mode requires a CUDA device.
        Higher recall is better. Max decode error compares cached and full predictions.""";

    /**
     * Runs the recall example for the selected mixer variants.
     *
     * @param args optional {@code --gpu} and {@code --model=} arguments, or {@code --help}
     * @throws IllegalArgumentException if the model or an option is invalid or an option is repeated
     * @throws AssertionError if the trained model misses the recall target or cached predictions diverge
     */
    public static void main(String[] args) {
        boolean gpu = false;
        String model = null;
        for (String arg : args) {
            if (arg.equals("--help")) {
                System.out.println(USAGE);
                return;
            } else if (arg.equals("--gpu") && !gpu) {
                gpu = true;
            } else if (arg.startsWith("--model=") && model == null) {
                model = arg.substring("--model=".length());
            } else {
                throw new IllegalArgumentException("Unknown or repeated option " + arg + "\n" + USAGE);
            }
        }
        var mixers = switch (model == null ? "all" : model) {
            case "1" -> List.of(new Mamba1(8));
            case "2" -> List.of(new Mamba2(8, 8));
            case "3-siso" -> List.of(new Mamba3(8, 8, 1));
            case "3-mimo" -> List.of(new Mamba3(8, 8, 2));
            case "3" -> List.of(new Mamba3(8, 8, 1), new Mamba3(8, 8, 2));
            case "all" -> List.of(new Mamba1(8), new Mamba2(8, 8),
                new Mamba3(8, 8, 1), new Mamba3(8, 8, 2));
            default -> throw new IllegalArgumentException("Unknown model " + model + "\n" + USAGE);
        };
        try (var target = ExampleDevice.open(gpu ? new String[] {"--gpu"} : new String[0])) {
            var test = sample(new Random(71), 64);
            System.out.printf(Locale.ROOT, "Previous-symbol recall | %d unseen positions | chance %.0f%%%n",
                64 * (LENGTH - 1), 100.0 / SYMBOLS);
            System.out.println("Mixer             Before    After   Train tokens/s   Max decode error");
            for (var mixer : mixers) {
                run(mixer, test, target.device());
            }
        }
    }

    // The symbol at t gives no information about t-1. A fifth class marks the start of the sequence.
    private static Batch sample(Random rng, int size) {
        Tensor tokens = Tensors.zeros(size, LENGTH);
        Tensor labels = Tensors.zeros(size, LENGTH, SYMBOLS + 1);
        for (int b = 0; b < size; b++) {
            int previous = SYMBOLS;
            for (int t = 0; t < LENGTH; t++) {
                labels.set(1, b, t, previous);
                previous = rng.nextInt(SYMBOLS);
                tokens.set(previous, b, t);
            }
        }
        return new Batch(new Tensor[] {tokens}, new Tensor[] {labels});
    }

    private static void run(MambaLayer mixer, Batch test, Device device) {
        var model = ModelLayout.of(Shape.of(LENGTH), new Embedding(SYMBOLS, WIDTH), mixer,
            new Dense(SYMBOLS + 1, new Softmax())).compile(42).to(device);
        var trainer = Trainer.of(model, TrainingConfig.of(new CrossEntropy(), new Adam(0.01)));
        var rng = new Random(37); // Replay the same training batches for every mixer.
        double before = accuracy(model.predict(test.first()).to(null), test.second()[0]);

        long start = System.nanoTime();
        for (int step = 0; step < STEPS; step++) {
            var batch = sample(rng, BATCH).to(device);
            var cache = StatesCache.withTraining();
            var outputs = trainer.forward(cache, batch.first());
            trainer.backward(cache, batch, outputs);
            trainer.resetGrad();
            if (device != null) device.closeResources();
        }
        double rate = 1e9 * STEPS * BATCH * LENGTH / (System.nanoTime() - start);

        model.layers().forEach(layer -> layer.freeze());
        Tensor predictions = model.predict(test.first()).to(null);
        double after = accuracy(predictions, test.second()[0]);
        double error = decodeError(model, test.first()[0], predictions);
        String name = "Mamba-" + mixer.config().version();
        if (mixer.config().version() == 3) name += " rank " + mixer.config().mimoRank();
        System.out.printf(Locale.ROOT, "%-16s %6.2f%%  %6.2f%%  %14.0f   %16.2g%n",
            name, before, after, rate, error);
        if (after < 90) {
            throw new AssertionError(name + " failed to learn previous-symbol recall");
        }
        if (!Double.isFinite(error) || error > 1e-4) {
            throw new AssertionError(name + " full and incremental predictions differ");
        }
    }

    private static double accuracy(Tensor y, Tensor labels) {
        int correct = 0;
        for (int b = 0; b < y.shapeAt(0); b++) {
            for (int t = 1; t < LENGTH; t++) { // Exclude the trivial start symbol.
                int best = 0;
                for (int i = 1; i <= SYMBOLS; i++) {
                    if (y.get(b, t, i) > y.get(b, t, best)) best = i;
                }
                if (labels.get(b, t, best) == 1) correct++;
            }
        }
        return 100.0 * correct / (y.shapeAt(0) * (LENGTH - 1));
    }

    private static double decodeError(Sequential model, Tensor tokens, Tensor full) {
        double worst = 0;
        try (var cache = StatesCache.forDecoding(LENGTH)) {
            for (int t = 0; t < LENGTH; t++) {
                Tensor next = model.predict(cache, tokens.slice(all(), point(t)))[0].to(null);
                Tensor expected = full.slice(all(), point(t));
                if (!Arrays.equals(expected.shape().dims(), next.shape().dims())) {
                    throw new AssertionError("Expected " + expected.shape() + " at step " + t + ", got " + next.shape());
                }
                float[] a = expected.data(), b = next.data();
                for (int i = 0; i < a.length; i++) {
                    worst = Math.max(worst, Math.abs(a[i] - b[i]));
                }
                cache.advance(1);
            }
        }
        return worst;
    }
}
