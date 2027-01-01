package org.brain4j.math.operations.mamba;

import org.silicon.api.kernel.ComputeSize;

import org.brain4j.math.Tensors;
import org.brain4j.math.gpu.device.Device;
import org.brain4j.math.gpu.kernel.KernelFactory;
import org.brain4j.math.tensor.Tensor;
import org.brain4j.math.tensor.autograd.Operation;
import org.brain4j.math.tensor.impl.GpuTensor;

/**
 * Rotates the B and C projections using a shared accumulated phase.
 * Rank one rotates adjacent coordinates. Higher ranks pair coordinates across the two halves of the state.
 *
 * @param state mutable phase cache for decoding, or {@code null} to start with zero phase
 */
public record MambaRotary(MambaState state) implements Operation {

    /**
     * Accumulates phase increments along time before rotating the current projections.
     * Records gradients for a full sequence when an operand tracks them.
     *
     * @param bc projections of shape {@code [batch, time, 2, rank, heads, stateSize]}, with B followed by C
     * @param increments per-head phase increments of shape {@code [batch, time, heads, stateSize / 4]}
     * @return a rotated copy with the same shape as {@code bc}
     */
    public Tensor apply(Tensor bc, Tensor increments) {
        return state == null && (bc.usesGrad() || increments.usesGrad())
            ? bc.forward(this, increments) : compute(bc, increments);
    }

    /**
     * {@inheritDoc}
     * <p>Inputs are ordered as in {@link #apply(Tensor, Tensor)}.
     */
    @Override
    public Tensor compute(Tensor... inputs) {
        if (inputs[0] instanceof GpuTensor) {
            return rotateGpu(inputs, null, null)[0];
        }

        Tensor result = inputs[0].copy();
        rotatePairs(result, inputs[1], null, null);
        return result;
    }

    /**
     * {@inheritDoc}
     * <p>Gradients are returned for the packed projections and the phase increments, in that order.
     */
    @Override
    public Tensor[] backward(Tensor gradOutput, Tensor output, Tensor... inputs) {
        if (inputs[0] instanceof GpuTensor) {
            return rotateGpu(inputs, gradOutput, output);
        }

        Tensor grad = gradOutput.copy();
        Tensor dPhase = Tensors.zerosLike(inputs[1]);

        rotatePairs(grad, inputs[1], output.data(), dPhase.data());
        return new Tensor[] {grad, dPhase};
    }

    private void rotatePairs(Tensor values, Tensor increments, float[] output, float[] dPhase) {
        double[] phase = state == null ? null : state.phase;
        int batch = values.shapeAt(0);
        int time = values.shapeAt(1);
        int rank = values.shapeAt(3);
        int heads = values.shapeAt(4);
        int n = values.shapeAt(5);
        int pairs = n / 4;
        float[] x = values.data();
        float[] delta = increments.data();

        for (int b = 0; b < batch; b++) {
            for (int h = 0; h < heads; h++) {
                for (int j = 0; j < pairs; j++) {
                    int pos = (b * heads + h) * pairs + j;
                    // A float prefix loses small increments at long offsets. Keep the running angle in double.
                    double angle = phase == null ? 0 : phase[pos];

                    for (int t = 0; t < time; t++) {
                        int row = b * time + t;
                        int i = (row * heads + h) * pairs + j;
                        angle += delta[i];
                        float cos = (float) Math.cos(angle);
                        float sin = (float) Math.sin(angle);

                        for (int r = 0; r < 2 * rank; r++) {
                            int base = ((row * 2 * rank + r) * heads + h) * n;
                            int u = base + (rank == 1 ? 2 * j : j);
                            int v = u + (rank == 1 ? 1 : n / 2);
                            if (dPhase != null) {
                                dPhase[i] += x[v] * output[u] - x[u] * output[v];
                            }
                            float s = dPhase == null ? sin : -sin;
                            float left = x[u];
                            x[u] = cos * left - s * x[v];
                            x[v] = s * left + cos * x[v];
                        }
                    }
                    if (phase != null) {
                        phase[pos] = angle;
                    }
                    // The adjoint of a prefix sum is a suffix sum.
                    if (dPhase != null) {
                        for (int t = time - 2; t >= 0; t--) {
                            int i = ((b * time + t) * heads + h) * pairs + j;
                            dPhase[i] += dPhase[i + heads * pairs];
                        }
                    }
                }
            }
        }
    }

    private Tensor[] rotateGpu(Tensor[] inputs, Tensor dy, Tensor output) {
        GpuTensor values = (GpuTensor) (dy == null ? inputs[0] : dy).copy();
        GpuTensor increments = (GpuTensor) inputs[1];
        Device device = values.device();

        int batch = values.shapeAt(0);
        int time = values.shapeAt(1);
        int rank = values.shapeAt(3);
        int heads = values.shapeAt(4);
        int n = values.shapeAt(5);

        GpuTensor grad = dy == null ? values : GpuTensor.empty(device, batch, time, heads, n / 4);
        KernelFactory.create(device, "mamba_rotary")
            .buffer(values.dataBuffer())
            .buffer(increments.dataBuffer())
            .buffer(((GpuTensor) (output == null ? inputs[0] : output)).dataBuffer())
            .buffer(grad.dataBuffer())
            .buffer(state == null ? values.dataBuffer() : state.memory)
            .intVal(batch)
            .intVal(time)
            .intVal(heads)
            .intVal(n)
            .intVal(rank)
            .intVal(dy != null ? 2 : state != null ? 1 : 0)
            .launch(device.queue(), new ComputeSize(increments.elements() / time, 1, 1), new ComputeSize(256, 1, 1));
        return dy == null ? new Tensor[] {values} : new Tensor[] {values, grad};
    }
}
