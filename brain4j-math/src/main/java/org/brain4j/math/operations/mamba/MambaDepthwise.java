package org.brain4j.math.operations.mamba;

import org.silicon.api.kernel.ComputeSize;

import org.brain4j.math.Tensors;
import org.brain4j.math.gpu.device.Device;
import org.brain4j.math.gpu.kernel.KernelFactory;
import org.brain4j.math.tensor.Tensor;
import org.brain4j.math.tensor.autograd.Operation;
import org.brain4j.math.tensor.impl.GpuTensor;

/**
 * Applies a causal depthwise convolution along the time axis.
 *
 * @param state mutable convolution history for decoding, or {@code null} for a full sequence with zero padding
 */
public record MambaDepthwise(MambaState state) implements Operation {

    /**
     * Convolves each channel independently and adds its bias.
     * Records gradients for a full sequence when an operand tracks them.
     *
     * @param x input of shape {@code [batch, time, channels]}
     * @param weight taps of shape {@code [width, channels]}, with the current token at the last tap
     * @param bias per-channel bias of shape {@code [channels]}
     * @return the convolved sequence with the same shape as the input
     */
    public Tensor apply(Tensor x, Tensor weight, Tensor bias) {
        return state == null && (x.usesGrad() || weight.usesGrad() || bias.usesGrad())
            ? x.forward(this, weight, bias) : compute(x, weight, bias);
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public int requiredInputs() {
        return 3;
    }

    /**
     * {@inheritDoc}
     * <p>Inputs are ordered as in {@link #apply(Tensor, Tensor, Tensor)}.
     */
    @Override
    public Tensor compute(Tensor... inputs) {
        if (inputs[0] instanceof GpuTensor) {
            return convolveGpu(inputs, null)[0];
        }

        Tensor out = Tensors.zerosLike(inputs[0]);
        apply(inputs, out.data(), null);
        return out;
    }

    /**
     * {@inheritDoc}
     * <p>Gradients are returned in input, weights and bias order.
     */
    @Override
    public Tensor[] backward(Tensor gradOutput, Tensor output, Tensor... inputs) {
        if (inputs[0] instanceof GpuTensor) {
            return convolveGpu(inputs, gradOutput);
        }

        Tensor[] grads = {
            Tensors.zerosLike(inputs[0]),
            Tensors.zerosLike(inputs[1]),
            Tensors.zerosLike(inputs[2])
        };

        apply(inputs, gradOutput.data(), grads);
        return grads;
    }

    private void apply(Tensor[] inputs, float[] y, Tensor[] grads) {
        float[] history = state == null ? null : state.history;
        float[] x = inputs[0].data(), w = inputs[1].data(), bias = inputs[2].data();
        float[] dx = grads == null ? null : grads[0].data();
        float[] dw = grads == null ? null : grads[1].data();
        float[] db = grads == null ? null : grads[2].data();
        int width = inputs[1].shapeAt(0);
        int time = inputs[0].shapeAt(1);
        int dim = bias.length;
        int past = (width - 1) * dim;

        for (int b = 0; b < inputs[0].shapeAt(0); b++) {
            for (int t = 0; t < time; t++) {
                int dst = (b * time + t) * dim;

                for (int k = history == null ? Math.max(0, width - 1 - t) : 0; k < width; k++) {
                    int offset = (t + k - width + 1) * dim;
                    int src = offset < 0 ? (b + 1) * past + offset : b * time * dim + offset;
                    float[] values = offset < 0 ? history : x;
                    int tap = k * dim;
                    if (grads == null) {
                        for (int c = 0; c < dim; c++) {
                            y[dst + c] += values[src + c] * w[tap + c];
                        }
                    } else {
                        for (int c = 0; c < dim; c++) {
                            dx[src + c] += y[dst + c] * w[tap + c];
                            dw[tap + c] += y[dst + c] * x[src + c];
                        }
                    }
                }
                for (int c = 0; c < dim; c++) {
                    if (grads == null) y[dst + c] += bias[c];
                    else db[c] += y[dst + c];
                }
            }
            if (history != null) {
                // A short chunk leaves some of the old prefix in the cache.
                int keep = Math.max(0, past - time * dim);
                System.arraycopy(history, b * past + past - keep, history, b * past, keep);
                System.arraycopy(x, (b + 1) * time * dim - (past - keep), history, b * past + keep, past - keep);
            }
        }
    }

    private Tensor[] convolveGpu(Tensor[] inputs, Tensor dy) {
        GpuTensor x = (GpuTensor) inputs[0];
        GpuTensor weights = (GpuTensor) inputs[1];
        GpuTensor bias = (GpuTensor) inputs[2];
        Device device = x.device();

        int batch = x.shapeAt(0);
        int time = x.shapeAt(1);
        int dim = x.shapeAt(2);
        int width = weights.shapeAt(0);

        GpuTensor result = GpuTensor.empty(device, batch, time, dim);
        GpuTensor dw = dy == null ? result : GpuTensor.empty(device, width, dim);
        GpuTensor db = dy == null ? result : GpuTensor.empty(device, dim);
        int count = state != null
            ? batch * dim
            : dy == null
            ? x.size()
            : Math.max(x.size(), dw.size());

        KernelFactory.create(device, "mamba_conv")
            .buffer(x.dataBuffer()).buffer(weights.dataBuffer())
            .buffer(bias.dataBuffer())
            .buffer(dy == null ? x.dataBuffer() : ((GpuTensor) dy).dataBuffer())
            .buffer(result.dataBuffer())
            .buffer(state == null ? result.dataBuffer() : state.memory)
            .buffer(dw.dataBuffer())
            .buffer(db.dataBuffer())
            .intVal(batch).intVal(time)
            .intVal(dim)
            .intVal(width)
            .intVal(dy != null ? 2 : state != null ? 1 : 0)
            .launch(device.queue(), new ComputeSize(count, 1, 1), new ComputeSize(256, 1, 1));

        return dy == null ? new Tensor[] {result} : new Tensor[] {result, dw, db};
    }
}
