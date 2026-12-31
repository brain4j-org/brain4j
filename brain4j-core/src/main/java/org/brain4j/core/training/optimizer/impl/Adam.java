package org.brain4j.core.training.optimizer.impl;

import java.util.Arrays;
import java.util.HashMap;
import java.util.Map;

import org.brain4j.core.training.optimizer.Optimizer;
import org.brain4j.math.Tensors;
import org.brain4j.math.gpu.device.Device;
import org.brain4j.math.tensor.Tensor;
import org.brain4j.math.tensor.impl.CpuTensor;
import org.brain4j.math.tensor.impl.GpuTensor;

/**
 * Applies adaptive updates with first and second moment estimates.
 * Use it as the default optimizer for fast, stable convergence.
 */
public class Adam implements Optimizer {

    /**
     * Configures exponential averaging and numerical stability.
     *
     * @param beta1 decay factor for the first moment
     * @param beta2 decay factor for the second moment
     * @param epsilon stabilizer added to the denominator
     */
    public record Config(double beta1, double beta2, double epsilon) {}

    protected final Adam.Config config;
    protected final Map<Tensor, Tensor> firstMomentum;
    protected final Map<Tensor, Tensor> secondMomentum;

    protected double beta1Timestep;
    protected double beta2Timestep;
    protected double learningRate;
    protected int timestep = 1;

    /**
     * Create an optimizer with default betas and epsilon.
     */
    public Adam(double learningRate) {
        this(learningRate, 0.9, 0.999, 1e-8);
    }

    /**
     * Create an optimizer with the given hyperparameters.
     */
    public Adam(double learningRate, double beta1, double beta2, double epsilon) {
        this.learningRate = learningRate;
        this.config = new Adam.Config(beta1, beta2, epsilon);
        this.firstMomentum = new HashMap<>();
        this.secondMomentum = new HashMap<>();

        resetState();
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public void initialize() {
        resetState();
    }

    private void resetState() {
        this.timestep = 1;
        this.beta1Timestep = config.beta1();
        this.beta2Timestep = config.beta2();
        this.firstMomentum.clear();
        this.secondMomentum.clear();
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public Tensor step(Tensor weights, Tensor gradient, int samples) {
        Tensor normalized = gradient.div(samples);
        Tensor first = firstMomentum.get(weights);
        Tensor second = secondMomentum.get(weights);

        if (first == null || second == null) {
            first = Tensors.zeros(normalized.shape().dims());
            second = Tensors.zeros(normalized.shape().dims());

            if (normalized instanceof GpuTensor gpuTensor) {
                Device device = gpuTensor.device();
                first = GpuTensor.persistent(first, device);
                second = GpuTensor.persistent(second, device);
            }

            firstMomentum.put(weights, first);
            secondMomentum.put(weights, second);
        }

        if (normalized instanceof CpuTensor cpu && !cpu.usesGrad()
            && first instanceof CpuTensor && second instanceof CpuTensor
            && Arrays.equals(cpu.strides(), first.strides())
            && Arrays.equals(cpu.shape().dims(), first.shape().dims())
            && Arrays.equals(cpu.shape().dims(), second.shape().dims())) {
            stepCpu(cpu.data(), first.data(), second.data());
            return cpu;
        }

        Tensor gradSquared = normalized.mul(normalized);

        first.mulHere(config.beta1());
        second.mulHere(config.beta2());

        Tensor gradBeta1 = normalized.mul(1 - config.beta1());
        Tensor gradBeta2 = gradSquared.mul(1 - config.beta2());

        first.addHere(gradBeta1.broadcastLike(first));
        second.addHere(gradBeta2.broadcastLike(second));

        double biasCorrection1 = 1 - beta1Timestep;
        double biasCorrection2 = 1 - beta2Timestep;

        Tensor mHat = first.div(biasCorrection1);
        Tensor vHat = second.div(biasCorrection2);

        return mHat.div(vHat.sqrt().add(config.epsilon())).mul(learningRate);
    }

    private void stepCpu(float[] update, float[] first, float[] second) {
        float beta1 = (float) config.beta1();
        float beta2 = (float) config.beta2();
        float gradScale = (float) (1 - config.beta1());
        float squareScale = (float) (1 - config.beta2());
        float correction1 = (float) (1 - beta1Timestep);
        float correction2 = (float) (1 - beta2Timestep);
        float epsilon = (float) config.epsilon();
        float rate = (float) learningRate;

        // Reuse the normalized gradient copy and preserve the rounding of the FP32 tensor operations.
        for (int i = 0; i < update.length; i++) {
            float grad = update[i];
            first[i] = first[i] * beta1 + grad * gradScale;
            second[i] = second[i] * beta2 + grad * grad * squareScale;
            float mHat = first[i] / correction1;
            float vHat = second[i] / correction2;
            update[i] = mHat / ((float) Math.sqrt(vHat) + epsilon) * rate;
        }
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public void postBatch() {
        this.timestep++;
        this.beta1Timestep *= config.beta1();
        this.beta2Timestep *= config.beta2();
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public double learningRate() {
        return learningRate;
    }

    public void setLearningRate(double learningRate) {
        if (!Double.isFinite(learningRate) || learningRate <= 0) {
            throw new IllegalArgumentException("Learning rate must be finite and positive");
        }
        this.learningRate = learningRate;
    }

    /**
     * Returns the Adam configuration.
     *
     * @return the configuration
     */
    public Config config() {
        return config;
    }
}
