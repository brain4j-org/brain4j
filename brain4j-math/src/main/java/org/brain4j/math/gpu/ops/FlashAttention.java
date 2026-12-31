package org.brain4j.math.gpu.ops;

import org.silicon.api.SiliconException;
import java.util.Arrays;

import org.silicon.api.kernel.ComputeSize;

import org.brain4j.math.gpu.GpuContext;
import org.brain4j.math.gpu.device.Device;
import org.brain4j.math.gpu.kernel.KernelFactory;
import org.brain4j.math.tensor.impl.GpuTensor;

/**
 * Runs fused scaled dot-product attention on GPU. Use it for memory-efficient
 * forward and backward attention without materializing the score matrix.
 */
public final class FlashAttention {

    private static final int TILE_SIZE = 16;

    private FlashAttention() {}

    /**
     * Holds forward output with per-row log-sum-exp. Use it when the backward
     * pass needs rescaling statistics.
     *
     * @param output attention output
     * @param lse log-sum-exp per query position
     */
    public record ForwardResult(GpuTensor output, GpuTensor lse) {}

    /**
     * Holds gradients for query, key, and value. Use it to update attention inputs.
     *
     * @param dQ query gradient
     * @param dK key gradient
     * @param dV value gradient
     */
    public record BackwardResult(GpuTensor dQ, GpuTensor dK, GpuTensor dV) {}

    /**
     * Run attention forward without returning statistics.
     *
     * @param query query tensor [batch, heads, seq, headDim]
     * @param key key tensor with the query shape
     * @param value value tensor with the query shape
     * @param scale softmax scale
     * @param causal whether to mask future positions
     * @return attention output
     */
    public static GpuTensor forward(
        GpuTensor query,
        GpuTensor key,
        GpuTensor value,
        float scale,
        boolean causal
    ) {
        ShapeInfo shape = validateForwardInputs(query, key, value);
        GpuTensor output = new GpuTensor(query.device(), query.shape().dims());

        dispatchForward("flash_attention_forward", query, key, value, output, null, shape, scale, causal);
        return output;
    }

    /**
     * Run attention forward and keep log-sum-exp.
     *
     * @param query query tensor [batch, heads, seq, headDim]
     * @param key key tensor with the query shape
     * @param value value tensor with the query shape
     * @param scale softmax scale
     * @param causal whether to mask future positions
     * @return output and log-sum-exp
     */
    public static ForwardResult forwardWithLse(
        GpuTensor query,
        GpuTensor key,
        GpuTensor value,
        float scale,
        boolean causal
    ) {
        ShapeInfo shape = validateForwardInputs(query, key, value);
        GpuTensor output = new GpuTensor(query.device(), query.shape().dims());
        GpuTensor lse = new GpuTensor(query.device(), new int[] { shape.batchSize, shape.numHeads, shape.seqLen });

        dispatchForward("flash_attention_forward_with_lse", query, key, value, output, lse, shape, scale, causal);
        return new ForwardResult(output, lse);
    }

    /**
     * Run tiled attention forward for small head dimensions.
     *
     * @param query query tensor [batch, heads, seq, headDim]
     * @param key key tensor with the query shape
     * @param value value tensor with the query shape
     * @param scale softmax scale
     * @param causal whether to mask future positions
     * @return output and log-sum-exp
     */
    public static ForwardResult forwardTiled(
        GpuTensor query,
        GpuTensor key,
        GpuTensor value,
        float scale,
        boolean causal
    ) {
        ShapeInfo shape = validateForwardInputs(query, key, value);

        if (shape.headDim > 64) {
            throw new IllegalArgumentException("Tiled FlashAttention supports headDim <= 64, got " + shape.headDim);
        }

        GpuTensor output = new GpuTensor(query.device(), query.shape().dims());
        GpuTensor lse = new GpuTensor(query.device(), new int[] { shape.batchSize, shape.numHeads, shape.seqLen });

        dispatchForward("flash_attention_forward_tiled", query, key, value, output, lse, shape, scale, causal);
        return new ForwardResult(output, lse);
    }

    /**
     * Run attention backward.
     *
     * @param query forward query
     * @param key forward key
     * @param value forward value
     * @param output forward output
     * @param gradOutput upstream output gradient
     * @param lse forward log-sum-exp
     * @param scale softmax scale
     * @param causal whether forward used a causal mask
     * @return query, key, and value gradients
     */
    public static BackwardResult backward(
        GpuTensor query,
        GpuTensor key,
        GpuTensor value,
        GpuTensor output,
        GpuTensor gradOutput,
        GpuTensor lse,
        float scale,
        boolean causal
    ) {
        ShapeInfo shape = validateBackwardInputs(query, key, value, output, gradOutput, lse);
        Device device = query.device();
        GpuTensor dQ = new GpuTensor(device, query.shape().dims());
        GpuTensor dK = new GpuTensor(device, key.shape().dims());
        GpuTensor dV = new GpuTensor(device, value.shape().dims());

        dispatchBackwardKV("flash_attention_backward", query, key, value, output, gradOutput, lse, dK, dV, shape, scale, causal);
        dispatchBackwardQ("flash_attention_backward_dq", query, key, value, output, gradOutput, lse, dQ, shape, scale, causal);

        return new BackwardResult(dQ, dK, dV);
    }

    /**
     * Run tiled attention backward.
     *
     * @param query forward query
     * @param key forward key
     * @param value forward value
     * @param output forward output
     * @param gradOutput upstream output gradient
     * @param lse forward log-sum-exp
     * @param scale softmax scale
     * @param causal whether forward used a causal mask
     * @return query, key, and value gradients
     */
    public static BackwardResult backwardTiled(
        GpuTensor query,
        GpuTensor key,
        GpuTensor value,
        GpuTensor output,
        GpuTensor gradOutput,
        GpuTensor lse,
        float scale,
        boolean causal
    ) {
        ShapeInfo shape = validateBackwardInputs(query, key, value, output, gradOutput, lse);
        Device device = query.device();
        GpuTensor dQ = new GpuTensor(device, query.shape().dims());
        GpuTensor dK = new GpuTensor(device, key.shape().dims());
        GpuTensor dV = new GpuTensor(device, value.shape().dims());

        try {
            dK.dataBuffer().write(new float[dK.size()]);
            dV.dataBuffer().write(new float[dV.size()]);
        } catch (SiliconException exception) {
            throw new RuntimeException("Failed to clear FlashAttention gradients", exception);
        }

        try (GpuContext.QueueHandle queue = GpuContext.getOrCreateQueue(device)) {
            KernelFactory.create(device, "flash_attention_backward_tiled")
                .buffer(query.dataBuffer())
                .buffer(key.dataBuffer())
                .buffer(value.dataBuffer())
                .buffer(output.dataBuffer())
                .buffer(gradOutput.dataBuffer())
                .buffer(lse.dataBuffer())
                .buffer(dQ.dataBuffer())
                .buffer(dK.dataBuffer())
                .buffer(dV.dataBuffer())
                .buffer(query.stridesBuffer())
                .buffer(key.stridesBuffer())
                .buffer(value.stridesBuffer())
                .buffer(output.stridesBuffer())
                .buffer(gradOutput.stridesBuffer())
                .buffer(dQ.stridesBuffer())
                .buffer(dK.stridesBuffer())
                .buffer(dV.stridesBuffer())
                .intVal(shape.batchSize)
                .intVal(shape.numHeads)
                .intVal(shape.seqLen)
                .intVal(shape.headDim)
                .floatVal(scale)
                .intVal(causal ? 1 : 0)
                .launch(queue.queue(), global(shape));
        }

        return new BackwardResult(dQ, dK, dV);
    }

    private static void dispatchForward(
        String kernelName,
        GpuTensor query,
        GpuTensor key,
        GpuTensor value,
        GpuTensor output,
        GpuTensor lse,
        ShapeInfo shape,
        float scale,
        boolean causal
    ) {
        Device device = query.device();

        try (GpuContext.QueueHandle queue = GpuContext.getOrCreateQueue(device)) {
            KernelFactory kernel = KernelFactory.create(device, kernelName)
                .buffer(query.dataBuffer())
                .buffer(key.dataBuffer())
                .buffer(value.dataBuffer())
                .buffer(output.dataBuffer());

            if (lse != null) {
                kernel.buffer(lse.dataBuffer());
            }

            kernel.buffer(query.stridesBuffer())
                .buffer(key.stridesBuffer())
                .buffer(value.stridesBuffer())
                .buffer(output.stridesBuffer())
                .intVal(shape.batchSize)
                .intVal(shape.numHeads)
                .intVal(shape.seqLen)
                .intVal(shape.headDim)
                .floatVal(scale)
                .intVal(causal ? 1 : 0);

            if ("flash_attention_forward_tiled".equals(kernelName)) {
                kernel.launch(queue.queue(), roundUpGlobal(shape), new ComputeSize(TILE_SIZE, 1, 1));
            } else {
                kernel.launch(queue.queue(), global(shape));
            }

        }
    }

    private static void dispatchBackwardKV(
        String kernelName,
        GpuTensor query,
        GpuTensor key,
        GpuTensor value,
        GpuTensor output,
        GpuTensor gradOutput,
        GpuTensor lse,
        GpuTensor dK,
        GpuTensor dV,
        ShapeInfo shape,
        float scale,
        boolean causal
    ) {
        Device device = query.device();

        try (GpuContext.QueueHandle queue = GpuContext.getOrCreateQueue(device)) {
            KernelFactory.create(device, kernelName)
                .buffer(query.dataBuffer())
                .buffer(key.dataBuffer())
                .buffer(value.dataBuffer())
                .buffer(output.dataBuffer())
                .buffer(gradOutput.dataBuffer())
                .buffer(lse.dataBuffer())
                .buffer(dK.dataBuffer())
                .buffer(dV.dataBuffer())
                .buffer(query.stridesBuffer())
                .buffer(key.stridesBuffer())
                .buffer(value.stridesBuffer())
                .buffer(output.stridesBuffer())
                .buffer(gradOutput.stridesBuffer())
                .buffer(dK.stridesBuffer())
                .buffer(dV.stridesBuffer())
                .intVal(shape.batchSize)
                .intVal(shape.numHeads)
                .intVal(shape.seqLen)
                .intVal(shape.headDim)
                .floatVal(scale)
                .intVal(causal ? 1 : 0)
                .launch(queue.queue(), global(shape));
        }
    }

    private static void dispatchBackwardQ(
        String kernelName,
        GpuTensor query,
        GpuTensor key,
        GpuTensor value,
        GpuTensor output,
        GpuTensor gradOutput,
        GpuTensor lse,
        GpuTensor dQ,
        ShapeInfo shape,
        float scale,
        boolean causal
    ) {
        Device device = query.device();

        try (GpuContext.QueueHandle queue = GpuContext.getOrCreateQueue(device)) {
            KernelFactory.create(device, kernelName)
                .buffer(query.dataBuffer())
                .buffer(key.dataBuffer())
                .buffer(value.dataBuffer())
                .buffer(output.dataBuffer())
                .buffer(gradOutput.dataBuffer())
                .buffer(lse.dataBuffer())
                .buffer(dQ.dataBuffer())
                .buffer(query.stridesBuffer())
                .buffer(key.stridesBuffer())
                .buffer(value.stridesBuffer())
                .buffer(output.stridesBuffer())
                .buffer(gradOutput.stridesBuffer())
                .buffer(dQ.stridesBuffer())
                .intVal(shape.batchSize)
                .intVal(shape.numHeads)
                .intVal(shape.seqLen)
                .intVal(shape.headDim)
                .floatVal(scale)
                .intVal(causal ? 1 : 0)
                .launch(queue.queue(), global(shape));
        }
    }

    private static ShapeInfo validateForwardInputs(
        GpuTensor query,
        GpuTensor key,
        GpuTensor value
    ) {
        requireSameDevice(query, key, value);
        requireRank4("query", query);
        requireRank4("key", key);
        requireRank4("value", value);

        int[] qShape = query.shape().dims();
        int[] kShape = key.shape().dims();
        int[] vShape = value.shape().dims();

        if (qShape[0] != kShape[0] || qShape[0] != vShape[0]
            || qShape[1] != kShape[1] || qShape[1] != vShape[1]
            || kShape[2] != vShape[2]
            || qShape[3] != kShape[3] || qShape[3] != vShape[3]) {
            throw new IllegalArgumentException(
                "FlashAttention expects Q, K, V shapes [batch, heads, seq, headDim] with matching batch/head/headDim. " +
                "Got Q=" + Arrays.toString(qShape) + ", K=" + Arrays.toString(kShape) + ", V=" + Arrays.toString(vShape)
            );
        }

        if (qShape[2] != kShape[2]) {
            throw new IllegalArgumentException("Only equal query/key sequence length is currently supported");
        }

        return new ShapeInfo(qShape[0], qShape[1], qShape[2], qShape[3]);
    }

    private static ShapeInfo validateBackwardInputs(
        GpuTensor query,
        GpuTensor key,
        GpuTensor value,
        GpuTensor output,
        GpuTensor gradOutput,
        GpuTensor lse
    ) {
        ShapeInfo shape = validateForwardInputs(query, key, value);
        requireSameDevice(query, output, gradOutput, lse);
        requireShape("output", output, query.shape().dims());
        requireShape("gradOutput", gradOutput, query.shape().dims());
        requireShape("lse", lse, new int[] { shape.batchSize, shape.numHeads, shape.seqLen });
        return shape;
    }

    private static void requireRank4(String name, GpuTensor tensor) {
        if (tensor.rank() != 4) {
            throw new IllegalArgumentException(name + " must have shape [batch, heads, seq, headDim]");
        }
    }

    private static void requireShape(String name, GpuTensor tensor, int[] expectedShape) {
        if (!Arrays.equals(tensor.shape().dims(), expectedShape)) {
            throw new IllegalArgumentException(
                name + " shape mismatch. Expected " + Arrays.toString(expectedShape) +
                ", got " + Arrays.toString(tensor.shape().dims())
            );
        }
    }

    private static void requireSameDevice(GpuTensor first, GpuTensor... others) {
        for (GpuTensor other : others) {
            if (!first.device().equals(other.device())) {
                throw new IllegalArgumentException("All FlashAttention tensors must be on the same GPU device");
            }

        }
    }

    private static ComputeSize global(ShapeInfo shape) {
        return new ComputeSize(shape.seqLen, shape.numHeads, shape.batchSize);
    }

    private static ComputeSize roundUpGlobal(ShapeInfo shape) {
        int roundedSeq = ((shape.seqLen + TILE_SIZE - 1) / TILE_SIZE) * TILE_SIZE;
        return new ComputeSize(roundedSeq, shape.numHeads, shape.batchSize);
    }

    private record ShapeInfo(int batchSize, int numHeads, int seqLen, int headDim) {}
}
