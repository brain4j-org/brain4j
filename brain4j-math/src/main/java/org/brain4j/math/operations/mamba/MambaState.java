package org.brain4j.math.operations.mamba;

import org.silicon.api.SiliconException;
import org.silicon.api.device.ComputeBuffer;

import org.brain4j.math.gpu.device.Device;
import org.brain4j.math.tensor.Tensor;

/** Per-layer decoding history. GPU storage must survive recycling the current batch's buffers. */
public final class MambaState implements AutoCloseable {
    final float[] ssm;
    final float[] previous;
    final float[] history;
    final double[] phase;
    final ComputeBuffer memory;
    final int prefix;
    private final Device device;
    private final Tensor decay;

    public static MambaState convolution(Device device, int batch, int inner, int n, int history, Tensor logA) {
        return new MambaState(device, batch, inner, n, history, logA);
    }

    public static MambaState rotary(Device device, int batch, int inner, int n, int heads) {
        return new MambaState(device, batch, inner, n, Math.multiplyExact(heads, n / 4), null);
    }

    private MambaState(Device device, int batch, int inner, int n, int prefixSize, Tensor logA) {
        int size = Math.multiplyExact(Math.multiplyExact(batch, inner), n);
        boolean rotary = logA == null;
        this.device = device;
        prefix = Math.multiplyExact(batch, prefixSize);
        ssm = device == null ? new float[size] : null;
        previous = device == null && rotary ? new float[size] : null;
        phase = device == null && rotary ? new double[prefix] : null;
        history = device == null && !rotary && prefix > 0 ? new float[prefix] : null;
        decay = device == null && !rotary ? logA.copy().mapHere(v -> -Math.exp(v)) : null;

        // The prefix holds convolution history or rotary phase. The scan owns the remaining slots.
        memory = device == null ? null : device.createBuffer(new float[
            Math.addExact(prefix, rotary ? Math.multiplyExact(2, size) : size)]);
    }

    /** The CPU transition is constant for the lifetime of a decoding session. */
    public Tensor decay() {
        return decay;
    }

    @Override
    public void close() {
        if (memory == null || !memory.alive()) return;
        try {
            device.queue().await();
            memory.free();
        } catch (SiliconException e) {
            throw new IllegalStateException("Failed to release Mamba state", e);
        }
    }
}
