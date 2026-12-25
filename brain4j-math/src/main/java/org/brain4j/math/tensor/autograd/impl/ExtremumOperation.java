package org.brain4j.math.tensor.autograd.impl;

import org.brain4j.math.Tensors;
import org.brain4j.math.tensor.Tensor;
import org.brain4j.math.tensor.autograd.Operation;
import org.brain4j.math.tensor.impl.GpuTensor;

/**
 * Global minimum or maximum, distributing gradients equally among ties.
 *
 * @param maximum whether to select the maximum instead of the minimum
 */
public record ExtremumOperation(boolean maximum) implements Operation {

    /**
     * {@inheritDoc}
     */
    @Override
    public int requiredInputs() {
        return 1;
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public Tensor compute(Tensor... inputs) {
        Tensor input = inputs[0];
        float value = maximum ? Float.NEGATIVE_INFINITY : Float.POSITIVE_INFINITY;

        for (int i = 0; i < input.elements(); i++) {
            float current = input.get(Tensors.unravelIndex(i, input.shape().dims()));
            value = maximum ? Math.max(value, current) : Math.min(value, current);
        }

        Tensor result = Tensors.create(new int[0], value);

        return input instanceof GpuTensor gpu ? result.to(gpu.device()) : result;
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public Tensor[] backward(Tensor gradOutput, Tensor output, Tensor... inputs) {
        Tensor input = inputs[0];
        float extremum = output.get();
        int count = 0;

        for (int i = 0; i < input.elements(); i++) {
            float value = input.get(Tensors.unravelIndex(i, input.shape().dims()));

            if (value == extremum || (Float.isNaN(value) && Float.isNaN(extremum))) {
                count++;
            }
        }

        Tensor result = Tensors.zeros(input.shape().dims());
        float share = count == 0 ? 0 : gradOutput.get() / count;

        for (int i = 0; i < input.elements(); i++) {
            int[] index = Tensors.unravelIndex(i, input.shape().dims());
            float value = input.get(index);

            if (value == extremum || (Float.isNaN(value) && Float.isNaN(extremum))) {
                result.set(share, index);
            }
        }

        return new Tensor[] { input instanceof GpuTensor gpu ? result.to(gpu.device()) : result };
    }
}
