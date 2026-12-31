package org.brain4j.math.operations.attention;

import org.silicon.api.SiliconException;
import org.silicon.api.device.ComputeBuffer;
import org.silicon.api.kernel.ComputeSize;

import org.brain4j.math.gpu.device.Device;
import org.brain4j.math.gpu.kernel.KernelFactory;
import org.brain4j.math.tensor.Tensor;
import org.brain4j.math.tensor.impl.GpuTensor;

/**
 * Keeps interleaved keys and values on the device across prediction buffer lifetimes.
 */
final class GpuCachedAttention implements CachedAttention {

    private static final int GROUP_SIZE = 64;

    private final Device device;
    private final int batch;
    private final int heads;
    private final int width;
    private final int capacity;
    private final ComputeBuffer history;
    private int length;

    GpuCachedAttention(Device device, int batch, int heads, int width, int capacity) {
        this.device = device;
        this.batch = batch;
        this.heads = heads;
        this.width = width;
        this.capacity = capacity;
        int elements = Math.multiplyExact(Math.multiplyExact(batch, capacity), Math.multiplyExact(2, width));
        this.history = device.createBuffer((long) elements * Float.BYTES);
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public int heads() {
        return heads;
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public Tensor forward(Tensor qkv, int position) {
        if (qkv.rank() != 3 || qkv.shapeAt(1) < 1) {
            throw new IllegalArgumentException("Expected a non-empty chunk of QKV projections");
        }

        int rows = qkv.shapeAt(1);

        if (!(qkv instanceof GpuTensor gpu) || gpu.device() != device || !history.alive()
            || gpu.strides()[2] != 1 || gpu.strides()[1] != 3 * width || gpu.strides()[0] != rows * 3 * width
            || position != length || rows > capacity - position || qkv.shapeAt(0) != batch || qkv.shapeAt(2) != 3 * width) {
            throw new IllegalArgumentException("Incompatible input for cached GPU attention");
        }

        int headSize = width / heads;
        int threads = Math.ceilDiv(headSize, GROUP_SIZE) * GROUP_SIZE;
        GpuTensor result = new GpuTensor(device, new int[] {batch, rows, width});

        KernelFactory.create(device, "cached_attention")
            .buffer(gpu.dataBuffer())
            .buffer(history)
            .buffer(result.dataBuffer())
            .intVal(rows)
            .intVal(heads)
            .intVal(headSize)
            .intVal(capacity)
            .intVal(position)
            .floatVal((float) (1.0 / Math.sqrt(headSize)))
            .launch(device.queue(), new ComputeSize(threads, rows, batch * heads), new ComputeSize(GROUP_SIZE, 1, 1));

        length += rows;
        return result;
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public void close() {
        if (history.alive()) {
            try {
                device.queue().await();
                history.free();
            } catch (SiliconException exception) {
                throw new RuntimeException("Failed to release cached attention buffer", exception);
            }
        }
    }
}
