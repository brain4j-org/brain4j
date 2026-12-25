package org.brain4j.math.operations.matmul;

import java.util.Arrays;
import java.util.Locale;
import java.util.Random;

import org.brain4j.math.tensor.Shape;
import org.brain4j.math.tensor.Tensor;
import org.brain4j.math.tensor.impl.CpuTensor;

/** Measures complete CPU matmul calls, including any packing and output allocation. */
public final class MatmulBenchmark {

    private static volatile Tensor result;
    private static final boolean PACKED = Boolean.getBoolean("matmul.packed");

    /**
     * Measures square CPU matrix products and checks sampled entries against a scalar reference.
     *
     * @param args positive matrix sizes, or no arguments for the default range from 64 to 4096
     * @throws NumberFormatException if a size is not a decimal integer
     */
    public static void main(String[] args) {
        int[] sizes = args.length == 0 ? new int[] {64, 128, 256, 512, 1024, 1536, 2048, 4096}
            : Arrays.stream(args).mapToInt(Integer::parseInt).toArray();

        System.out.printf("Java %s, %d processors, vector module %s%n", Runtime.version(),
            Runtime.getRuntime().availableProcessors(), ModuleLayer.boot().findModule("jdk.incubator.vector").isPresent());

        System.out.println(PACKED ? "B stored by column" : "B stored by row");
        Random random = new Random(42);
        Tensor warmup = matrix(256, random);
        Tensor right = PACKED ? warmup.transpose() : warmup;
        long start = System.nanoTime();

        do {
            result = warmup.matmul(right);
        } while (System.nanoTime() - start < 2_000_000_000L);

        for (int size : sizes) {
            measure(size);
        }
    }

    private static Tensor matrix(int size, Random random) {
        Tensor tensor = new CpuTensor(Shape.of(size, size));
        float[] data = tensor.data();

        for (int i = 0; i < data.length; i++) {
            data[i] = random.nextFloat() - 0.5f;
        }

        return tensor;
    }

    private static void verifySamples(float[] a, float[] b, float[] c, int size, Random random) {
        for (int sample = 0; sample < 64; sample++) {
            int row = random.nextInt(size);
            int col = random.nextInt(size);
            double expected = 0;

            for (int k = 0; k < size; k++) {
                expected += (double) a[row * size + k] * b[k * size + col];
            }

            double error = Math.abs(expected - c[row * size + col]);

            if (!(error <= 1e-4 + 1e-5 * Math.abs(expected))) {
                throw new AssertionError("Invalid product at " + row + ", " + col + " (error " + error + ")");
            }
        }
    }

    private static void measure(int size) {
        Random random = new Random(size);
        Tensor a = matrix(size, random);
        Tensor b = matrix(size, random);
        Tensor right = PACKED ? b.transpose().copy().transpose() : b;
        long work = (long) size * size * size;
        int calls = (int) Math.max(1, 100_000_000L / work);
        double[] times = new double[size >= 2048 ? 3 : 7];

        for (int sample = -1; sample < times.length; sample++) {
            long start = System.nanoTime();

            for (int i = 0; i < calls; i++) {
                result = a.matmul(right);
            }

            if (sample >= 0) {
                times[sample] = (System.nanoTime() - start) / 1e6 / calls;
            }
        }

        verifySamples(a.data(), b.data(), result.data(), size, random);
        Arrays.sort(times);
        double median = times[times.length / 2];
        System.out.printf(Locale.ROOT, "%4d  %10.4f ms  %7.2f GFLOP/s  last=%g  %s%n", size, median,
            2.0 * work / median / 1e6, result.data()[size * size - 1], Arrays.toString(times));
    }
}
