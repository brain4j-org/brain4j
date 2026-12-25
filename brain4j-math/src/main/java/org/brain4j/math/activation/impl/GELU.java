package org.brain4j.math.activation.impl;

import org.brain4j.math.Tensors;
import org.brain4j.math.activation.Activation;
import org.brain4j.math.commons.D2DFunction;
import org.brain4j.math.operations.ParallelMap;
import org.brain4j.math.tensor.Tensor;
import org.brain4j.math.tensor.impl.CpuTensor;
import org.brain4j.math.weightsinit.WeightInit;
import org.brain4j.math.weightsinit.impl.NormalXavierInit;

import static org.brain4j.math.Constants.PI;

/**
 * Applies the hyperbolic tangent approximation of the Gaussian error linear unit.
 */
public class GELU implements Activation {

    private static final double SCALE = Math.sqrt(2 / PI);
    private static final double CUBIC = 0.044715;

    /**
     * {@inheritDoc}
     */
    @Override
    public WeightInit defaultWeightInit() {
        return new NormalXavierInit();
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public double activate(double input) {
        return 0.5 * input * (1 + tanhTerm(input));
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public double derivative(double input) {
        double t = tanhTerm(input);
        double slope = 1 + 3 * CUBIC * (input * input);
        return 0.5 * (1 + t) + 0.5 * input * (1 - t * t) * SCALE * slope;
    }

    private static double tanhTerm(double input) {
        return Math.tanh(SCALE * (input + CUBIC * (input * input * input)));
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public Tensor activate(Tensor input) {
        if (input instanceof CpuTensor) {
            return map(input, this::activate);
        }

        return Activation.super.activate(input);
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public Tensor derivative(Tensor input, Tensor output, Tensor gradOut) {
        if (input instanceof CpuTensor) {
            Tensor derivative = map(input, this::derivative);
            return gradOut == null ? derivative : gradOut.mul(derivative);
        }

        return Activation.super.derivative(input, output, gradOut);
    }

    private static Tensor map(Tensor input, D2DFunction function) {
        float[] values = input.data().clone();
        ParallelMap.map(function, values);
        return Tensors.create(input.shape(), values);
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public String kernelPrefix() {
        return "gelu";
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public int activationId() {
        return 7;
    }
}
