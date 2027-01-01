package org.brain4j.math.operations.mamba;

import org.silicon.api.SiliconException;
import org.silicon.api.device.ComputeBuffer;

import org.brain4j.math.gpu.device.Device;
import org.brain4j.math.tensor.Tensor;

/**
 * Holds one layer's recurrent state and convolution history or rotary phase during decoding.
 * GPU buffers remain valid across batch-pool resets. Close the state when decoding ends.
 */
public final class MambaState implements AutoCloseable {

    private final Device device;
    private final Tensor decay;

    final ComputeBuffer memory;
    final int prefix;
    final float[] ssm;
    final float[] previous;
    final float[] history;
    final double[] phase;

    /**
     * Allocates the recurrent state for Mamba-1 or Mamba-2.
     *
     * @param device target GPU, or {@code null} for CPU
     * @param batch batch size
     * @param inner number of expanded channels
     * @param n state width per channel
     * @param history number of convolution history elements per sequence, zero for one tap
     * @param logA log-decay parameter used to cache the transition on CPU
     * @return zero-initialized decoding state
     */
    public static MambaState convolution(Device device, int batch, int inner, int n, int history, Tensor logA) {
        return new MambaState(device, batch, inner, n, history, logA);
    }

    /**
     * Allocates recurrent state, previous inputs and rotary phases for Mamba-3.
     *
     * @param device target GPU, or {@code null} for CPU
     * @param batch batch size
     * @param inner number of expanded channels
     * @param n state width per channel
     * @param heads number of heads that track rotary phases
     * @return zero-initialized decoding state
     */
    public static MambaState rotary(Device device, int batch, int inner, int n, int heads) {
        return new MambaState(device, batch, inner, n, Math.multiplyExact(heads, n / 4), null);
    }

    private MambaState(Device device, int batch, int inner, int n, int prefixSize, Tensor logA) {
        this.device = device;

        boolean rotary = logA == null;
        int size = Math.multiplyExact(Math.multiplyExact(batch, inner), n);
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

    /**
     * Returns the transition cached for the lifetime of a CPU convolutional decoding session.
     *
     * @return the cached decay tensor, or {@code null} for a GPU or rotary state
     */
    public Tensor decay() {
        return decay;
    }

    /**
     * Releases device storage after all pending work on the device queue completes.
     *
     * @throws IllegalStateException if waiting for or releasing the device buffer fails
     */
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
