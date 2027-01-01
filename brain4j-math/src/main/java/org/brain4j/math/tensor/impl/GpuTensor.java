package org.brain4j.math.tensor.impl;

import java.util.Arrays;

import org.silicon.api.SiliconException;
import org.silicon.api.backend.BackendType;
import org.silicon.api.device.ComputeBuffer;
import org.silicon.api.function.ComputeModule;
import org.silicon.api.kernel.ComputeSize;
import org.silicon.api.slang.SlangCompiler;

import org.brain4j.math.Tensors;
import org.brain4j.math.activation.Activation;
import org.brain4j.math.commons.Commons;
import org.brain4j.math.commons.Range;
import org.brain4j.math.gpu.GpuContext;
import org.brain4j.math.gpu.device.Device;
import org.brain4j.math.gpu.kernel.KernelFactory;
import org.brain4j.math.tensor.Shape;
import org.brain4j.math.tensor.Tensor;
import org.brain4j.math.tensor.TensorKey;
import org.brain4j.math.tensor.Usage;
import org.brain4j.math.tensor.autograd.impl.BroadcastOperation;
import org.brain4j.math.tensor.autograd.impl.ConcatOperation;
import org.brain4j.math.tensor.autograd.impl.ConvolveOperation;
import org.brain4j.math.tensor.autograd.impl.MatMulOperation;
import org.brain4j.math.tensor.autograd.impl.ReshapeOperation;
import org.brain4j.math.tensor.autograd.impl.SliceOperation;
import org.brain4j.math.tensor.autograd.impl.SoftmaxOperation;
import org.brain4j.math.tensor.autograd.impl.SumOperation;
import org.brain4j.math.tensor.autograd.impl.TransposeOperation;

import static java.util.Arrays.stream;

/**
 * Stores tensor data in GPU buffers. Use it for accelerated execution with
 * Silicon kernels.
 */
public class GpuTensor extends BaseTensor {

    private static final int TILE_SIZE = 16;

    private final Device device;
    private final ComputeBuffer stridesBuffer;
    private final ComputeBuffer dataBuffer;
    private final boolean persistent;
    private final int size;

    /**
     * Allocates a pooled tensor for a kernel that overwrites every element.
     *
     * @param device target device
     * @param shape lengths of the tensor axes
     * @return the tensor with uninitialized contents
     */
    public static GpuTensor empty(Device device, int... shape) {
        return new GpuTensor(device, shape, Tensors.computeStrides(shape));
    }

    /**
     * Create a GPU tensor with computed strides.
     *
     * @param device target device
     * @param shape tensor shape
     * @param data initial data, or empty for zeros
     */
    public GpuTensor(Device device, int[] shape, float... data) {
        this(device, false, shape, data);
    }

    /**
     * Create a GPU tensor with explicit strides.
     *
     * @param device target device
     * @param shape tensor shape
     * @param strides stride per dimension
     * @param data initial data, or empty for zeros
     */
    public GpuTensor(Device device, int[] shape, int[] strides, float... data) {
        this(device, shape, strides);

        if (data.length != 0) {
            writeBuffer(dataBuffer(), data);
        }

    }

    /**
     * Create a GPU tensor, optionally bypassing the buffer pool.
     *
     * @param device target device
     * @param persistent whether to bypass pooling
     * @param shape tensor shape
     * @param data initial data, or empty for zeros
     */
    public GpuTensor(Device device, boolean persistent, int[] shape, float... data) {
        this.device = device;
        this.persistent = persistent;
        this.size = Tensors.computeSize(shape);
        this.shape = shape;
        this.strides = Tensors.computeStrides(shape);

        TensorKey stridesKey = new TensorKey(Usage.STRIDES, shape);
        TensorKey dataKey = new TensorKey(Usage.DATA, shape);

        if (persistent) {
            // Persistent tensors must bypass the batch pool to stay alive.
            this.stridesBuffer = device.createBuffer(strides);
            this.dataBuffer = device.createBuffer(data);
        } else {

            this.stridesBuffer = device.acquire(stridesKey, () -> device.createBuffer(strides));
            this.dataBuffer = device.acquire(dataKey, () -> {
                float[] newData = data.length != 0 ? data : new float[size];
                return device.createBuffer(newData);
            });

            if (data.length != 0) {
                writeBuffer(this.dataBuffer, data);
            }

        }
    }

    /**
     * Share a buffer from another allocation.
     *
     * @param device target device
     * @param shape tensor shape
     * @param otherBuffer buffer to copy from
     */
    public GpuTensor(Device device, int[] shape, ComputeBuffer otherBuffer) {
        this.device = device;
        this.persistent = false;
        this.size = Tensors.computeSize(shape);
        this.shape = shape;
        this.strides = Tensors.computeStrides(shape);

        TensorKey stridesKey = new TensorKey(Usage.STRIDES, shape);
        TensorKey dataKey = new TensorKey(Usage.DATA, shape);

        this.stridesBuffer = device.acquire(stridesKey, () -> device.createBuffer(strides));
        this.dataBuffer = device.acquire(dataKey, otherBuffer::copy);
        copyBuffer(otherBuffer, dataBuffer);
    }

    /**
     * Create an empty GPU tensor with explicit strides.
     *
     * @param device target device
     * @param shape tensor shape
     * @param strides stride per dimension
     */
    public GpuTensor(Device device, int[] shape, int[] strides) {
        this.device = device;
        this.persistent = false;
        this.size = Tensors.computeSize(shape);
        this.shape = shape;
        this.strides = strides;

        TensorKey stridesKey = new TensorKey(Usage.OTHER, strides);
        TensorKey dataKey = new TensorKey(Usage.DATA, shape);

        long dataSize = (long) Float.BYTES * this.size;

        this.stridesBuffer = device.acquire(stridesKey, () -> device.createBuffer(strides));
        this.dataBuffer = device.acquire(dataKey, () -> device.createBuffer(dataSize));
    }

    /**
     * Create a view sharing the reference buffer.
     *
     * @param reference tensor sharing its buffer
     * @param newShape view shape
     */
    public GpuTensor(GpuTensor reference, int[] newShape) {
        this.device = reference.device;
        this.persistent = false;
        this.size = Tensors.computeSize(newShape);
        this.shape = newShape;
        this.strides = Tensors.computeStrides(newShape);

        TensorKey stridesKey = new TensorKey(Usage.STRIDES, newShape);

        this.stridesBuffer = device.acquire(stridesKey, () -> device.createBuffer(strides));
        this.dataBuffer = reference.dataBuffer;
    }

    private GpuTensor(GpuTensor reference, int[] newShape, int[] newStrides) {
        this.device = reference.device;
        this.persistent = false;
        this.size = Tensors.computeSize(newShape);
        this.shape = newShape;
        this.strides = newStrides;

        TensorKey stridesKey = new TensorKey(Usage.OTHER, newStrides);

        this.stridesBuffer = device.acquire(stridesKey, () -> device.createBuffer(newStrides));
        this.dataBuffer = reference.dataBuffer;
    }

    /**
     * Copy a tensor into persistent GPU memory.
     *
     * @param first source tensor
     * @param device target device
     * @return persistent GPU tensor
     */
    public static GpuTensor persistent(Tensor first, Device device) {
        return new GpuTensor(device, true, first.shape().dims(), first.data());
    }

    /**
     * Check whether the buffer bypasses pooling.
     *
     * @return true when persistent
     */
    public boolean isPersistent() {
        return persistent;
    }

    /**
     * Get the owning device.
     *
     * @return device
     */
    public Device device() {
        return device;
    }

    /**
     * Get the data buffer.
     *
     * @return data buffer
     */
    public ComputeBuffer dataBuffer() {
        return dataBuffer;
    }

    /**
     * Get the strides buffer.
     *
     * @return strides buffer
     */
    public ComputeBuffer stridesBuffer() {
        return stridesBuffer;
    }

    /**
     * Get the element count.
     *
     * @return number of elements
     */
    public int size() {
        return size;
    }

    private static String shaderRoot(Device device) {
        return device.context().backendType() == BackendType.METAL ? "shaders/metal/" : "shaders/";
    }

    /**
     * Compile and register the standard GPU kernels.
     * CUDA Mamba kernels are compiled when first requested.
     *
     * @param device target device
     * @throws RuntimeException if a kernel cannot be compiled or registered
     */
    public static void initKernels(Device device) {
        try {
            SlangCompiler compiler = new SlangCompiler(device.context());
            String shaderRoot = shaderRoot(device);

            for (String name : new String[] {"cached_attention", "gemv", "affine_layer_norm"}) {
                ComputeModule module = compiler.compileFromResource(shaderRoot + "inference/" + name + ".slang");
                GpuContext.storeModule(device, name, module);
                GpuContext.register(device, name, module);
            }

            String[] activationKernels = {
                "activation_forward", "activation_backward",
                "elu_forward", "elu_backward", "gelu_forward", "gelu_backward",
                "leakyrelu_forward", "leakyrelu_backward", "linear_forward", "linear_backward",
                "mish_forward", "mish_backward", "relu_forward", "relu_backward",
                "sigmoid_forward", "sigmoid_backward", "softmax_forward", "softmax_backward",
                "softplus_forward", "softplus_backward", "swish_forward", "swish_backward",
                "tanh_forward", "tanh_backward"
            };

            for (String k : activationKernels) {
                ComputeModule m = compiler.compileFromResource(shaderRoot + "activations/" + k + ".slang");
                GpuContext.storeModule(device, "activations_" + k, m);
                GpuContext.register(device, k, m);
            }

            String[] tensorOpsKernels = {
                "matmul", "matmul_batched", "matmul_legacy",
                "slice", "slice_backward_scatter", "layer_norm", "broadcast_to",
                "add_op", "sub_op", "mul_op", "div_op", "pow_op",
                "add", "sub", "mul", "div",
                "sum_along_dim", "softmax_last_dim",
                "concat_last_dim", "concat_copy_a", "concat_copy_b", "copy_strided",
                "gather_forward", "gather_backward_grouped"
            };

            for (String k : tensorOpsKernels) {
                ComputeModule m = compiler.compileFromResource(shaderRoot + "tensor_ops/" + k + ".slang");
                GpuContext.storeModule(device, "tensor_ops_" + k, m);
                GpuContext.register(device, k, m);
            }

            String[] scalarKernels = {
                "mask", "add_scalar", "sub_scalar", "mul_scalar",
                "div_scalar", "pow_scalar", "sqrt_op", "fill_const"
            };

            for (String k : scalarKernels) {
                ComputeModule m = compiler.compileFromResource(shaderRoot + "elementary_ops/" + k + ".slang");
                GpuContext.storeModule(device, "elementary_ops_" + k, m);
                GpuContext.register(device, k, m);
            }

            String[] gradientClipKernels = {
                "hard_clip", "l2_clip", "l2_clip_from_scale",
                "l2_norm_squared_reduce", "l2_sum_reduce", "l2_norm_squared_final",
                "l2_norm_squared_single_block", "l2_norm_sqrt", "compute_l2_clip_scale"
            };

            for (String k : gradientClipKernels) {
                ComputeModule m = compiler.compileFromResource(shaderRoot + "gradient_clippers/" + k + ".slang");
                GpuContext.storeModule(device, "gradient_clippers_" + k, m);
                GpuContext.register(device, k, m);
            }

            String[] convolutionKernels = {
                "conv2d_nchw", "conv2d_nchw_shared", "conv2d_backward_input_nchw", "conv2d_backward_filter_nchw",
                "convolve1d_direct", "convolve1d_fft", "convolve2d_direct", "convolve2d_fft_extract"
            };

            for (String k : convolutionKernels) {
                ComputeModule m = compiler.compileFromResource(shaderRoot + "convolution/" + k + ".slang");
                GpuContext.storeModule(device, "convolution_" + k, m);
                GpuContext.register(device, k, m);
            }

            ComputeModule complexM = compiler.compileFromResource(shaderRoot + "complex_ops/complex_pointwise_mul.slang");
            GpuContext.storeModule(device, "complex_ops", complexM);
            GpuContext.register(device, "complex_pointwise_mul", complexM);

            String[] flashAttentionKernels = {
                "flash_attention_forward", "flash_attention_forward_with_lse",
                "flash_attention_backward", "flash_attention_backward_dq",
                "flash_attention_forward_tiled", "flash_attention_backward_tiled"
            };

            for (String k : flashAttentionKernels) {
                ComputeModule m = compiler.compileFromResource(shaderRoot + "flash_attention/" + k + ".slang");
                GpuContext.storeModule(device, "flash_attention_" + k, m);
                GpuContext.register(device, k, m);
            }

            String[] poolingKernels = { "max_pool_forward", "max_pool_backward" };

            for (String k : poolingKernels) {
                ComputeModule m = compiler.compileFromResource(shaderRoot + "pooling/" + k + ".slang");
                GpuContext.storeModule(device, "pooling_" + k, m);
                GpuContext.register(device, k, m);
            }

            String[] mambaKernels = {"mamba_conv", "mamba_rotary", "mamba_scan", "mamba_bc"};
            for (String kernel : mambaKernels) {
                GpuContext.registerLazy(device, kernel, () -> compileMambaKernel(device, kernel));
            }
        } catch (Throwable e) {

            throw new RuntimeException("Failed to initialize GPU kernels", e);
        }
    }

    private static ComputeModule compileMambaKernel(Device device, String kernel) {
        BackendType backend = device.context().backendType();
        if (backend != BackendType.CUDA) {
            throw new UnsupportedOperationException("Mamba GPU kernels require CUDA, got " + backend);
        }

        String path = "shaders/mamba/" + kernel + ".slang";
        try {
            return new SlangCompiler(device.context()).compileFromResource(path);
        } catch (SiliconException | IllegalArgumentException failure) {
            throw new IllegalStateException("Failed to compile Mamba kernel " + path, failure);
        }
    }

    private int roundUp(int globalSize) {
        int r = globalSize % TILE_SIZE;

        if (r == 0) {
            return globalSize;
        }

        return globalSize + TILE_SIZE - r;
    }

    private Tensor launchScalarKernel(String kernelName, float value) {
        try (GpuContext.QueueHandle qh = GpuContext.getOrCreateQueue(device)) {
            int workSize = Math.max(1, size);

            KernelFactory.create(device, kernelName)
                .buffer(dataBuffer)
                .floatVal(value)
                .intVal(size)
                .launch(qh.queue(), workSize);
        } catch (Throwable e) {

            throw new RuntimeException("Failed to launch scalar kernel: " + kernelName, e);
        }

        return this;
    }

    private Tensor launchElementaryKernel(String kernelName, Tensor other) {
        if (!(other instanceof GpuTensor B)) {
            return launchElementaryKernel(kernelName, other.to(device));
        }

        int rankA = shape.length;
        int rankB = B.shape.length;

        for (int d = 0; d < rankA; d++) {
            int db = d - (rankA - rankB);
            int bDim = db >= 0 ? B.shape[db] : 1;

            if (shape[d] != bDim && bDim != 1) {
                throw new IllegalArgumentException(
                    "Incompatible shapes for broadcasting: " + Arrays.toString(shape) + " vs " + Arrays.toString(B.shape)
                );
            }
        }

        int[] aFlatStrides = Tensors.computeStrides(shape);
        int[] bEffStrides = new int[rankA];
        int dimOffset = rankA - rankB;

        for (int d = 0; d < rankA; d++) {
            int db = d - dimOffset;

            if (db < 0) {
                bEffStrides[d] = 0;
            } else if (B.shape[db] == 1) {

                bEffStrides[d] = 0;
            } else {

                bEffStrides[d] = B.strides[db];
            }
        }

        int sameShape = Arrays.equals(shape, B.shape) ? 1 : 0;

        TensorKey aShapeKey = new TensorKey(Usage.OTHER, shape);
        TensorKey aFlatStridesKey = new TensorKey(Usage.OTHER, aFlatStrides);
        TensorKey bEffStridesKey = new TensorKey(Usage.OTHER, bEffStrides);

        ComputeBuffer aShapeBuffer = device.acquire(aShapeKey, () -> device.createBuffer(shape));
        ComputeBuffer aFlatStridesBuffer = device.acquire(aFlatStridesKey, () -> device.createBuffer(aFlatStrides));
        ComputeBuffer bEffStridesBuffer = device.acquire(bEffStridesKey, () -> device.createBuffer(bEffStrides));

        try (GpuContext.QueueHandle qh = GpuContext.getOrCreateQueue(device)) {
            int workSize = Math.max(1, size);

            KernelFactory.create(device, kernelName)
                .buffer(dataBuffer)
                .buffer(B.dataBuffer)
                .intVal(size)
                .buffer(aShapeBuffer)
                .buffer(aFlatStridesBuffer)
                .buffer(bEffStridesBuffer)
                .intVal(rankA)
                .intVal(sameShape)
                .launch(qh.queue(), workSize);
        } catch (Throwable e) {

            throw new RuntimeException("Failed to launch elementary kernel: " + kernelName, e);
        }

        return this;
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public Tensor to(Object deviceObj) {
        if (deviceObj == null) {
            Tensor result = new CpuTensor(Shape.of(shape), contiguousData());
            result.setAutogradContext(autogradContext);
            return result;
        }

        if (deviceObj instanceof Device targetDevice) {

            if (targetDevice == device) {
                return this;
            }

            GpuTensor result = new GpuTensor(targetDevice, shape, contiguousData());
            result.setAutogradContext(autogradContext);
            return result;
        }

        return this;
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public Tensor transpose(int dim1, int dim2) {
        if (usesGrad()) return forward(new TransposeOperation(dim1, dim2));

        int rank = shape.length;

        if (rank == 1) {
            return reshape(1, elements());
        }

        int[] newShape = shape.clone();
        newShape[dim1] = shape[dim2];
        newShape[dim2] = shape[dim1];

        int[] newStrides = strides.clone();
        newStrides[dim2] = strides[dim1];
        newStrides[dim1] = strides[dim2];

        GpuTensor view = new GpuTensor(this, newShape, newStrides);
        view.transposed = !transposed;

        return view;
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public Tensor addHere(Tensor other) {
        return launchElementaryKernel("add_op", other);
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public Tensor addHere(double value) {
        return launchScalarKernel("add_scalar", (float) value);
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public Tensor subHere(Tensor other) {
        return launchElementaryKernel("sub_op", other);
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public Tensor subHere(double value) {
        return launchScalarKernel("sub_scalar", (float) value);
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public Tensor mulHere(Tensor other) {
        return launchElementaryKernel("mul_op", other);
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public Tensor mulHere(double value) {
        return launchScalarKernel("mul_scalar", (float) value);
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public Tensor divHere(Tensor other) {
        return launchElementaryKernel("div_op", other);
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public Tensor divHere(double value) {
        return launchScalarKernel("div_scalar", (float) value);
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public Tensor powHere(Tensor other) {
        return launchElementaryKernel("pow_op", other);
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public Tensor powHere(double value) {
        return launchScalarKernel("pow_scalar", (float) value);
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public Tensor sqrtHere() {
        try (GpuContext.QueueHandle qh = GpuContext.getOrCreateQueue(device)) {
            int workSize = Math.max(1, size);

            KernelFactory.create(device, "sqrt_op")
                .buffer(dataBuffer)
                .intVal(size)
                .launch(qh.queue(), workSize);
        } catch (Throwable e) {

            throw new RuntimeException("Failed to launch sqrt kernel", e);
        }

        return this;
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public Tensor activate(Activation activation) {
        return super.activate(activation);
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public Tensor linear(Tensor weights, Tensor bias) {
        if (weights instanceof GpuTensor matrix && bias instanceof GpuTensor shift
            && !shift.usesGrad() && shift.device == device && shift.rank() == 1 && shift.strides[0] == 1
            && canUseGemv(matrix) && shift.size == matrix.shapeAt(-1)) {
            return gemv(matrix, shift);
        }

        return super.linear(weights, bias);
    }

    private boolean canUseGemv(GpuTensor matrix) {
        return !usesGrad() && !matrix.usesGrad() && device == matrix.device
            && rank() >= 2 && size > 0 && size == shapeAt(-1) && strides[rank() - 1] == 1
            && matrix.rank() == 2 && matrix.shape[0] == size && matrix.shape[1] >= 32
            && matrix.strides[0] == matrix.shape[1] && matrix.strides[1] == 1;
    }

    private Tensor gemv(GpuTensor matrix, GpuTensor bias) {
        int columns = matrix.shape[1];
        int[] outputShape = shape.clone();
        outputShape[rank() - 1] = columns;
        GpuTensor result = new GpuTensor(device, outputShape);
        int threads = Math.ceilDiv(columns, 32) * 256;

        KernelFactory.create(device, "gemv")
            .buffer(dataBuffer)
            .buffer(matrix.dataBuffer)
            .buffer(bias == null ? matrix.dataBuffer : bias.dataBuffer)
            .buffer(result.dataBuffer)
            .intVal(size)
            .intVal(columns)
            .intVal(bias == null ? 0 : 1)
            .launch(device.queue(), new ComputeSize(threads, 1, 1), new ComputeSize(256, 1, 1));

        return result;
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public Tensor matmul(Tensor other) {
        if (usesGrad() || other.usesGrad()) {
            return forward(new MatMulOperation(), other);
        }

        if (!(other instanceof GpuTensor B)) {
            return matmul(other.to(device));
        }

        if (canUseGemv(B)) {
            return gemv(B, null);
        }

        // Stride-aware matmul reads views directly without materialization.
        int[] shapeA = shape;
        int[] shapeB = B.shape;

        if (shapeA.length < 2 || shapeB.length < 2) {
            throw new IllegalArgumentException("Both tensors must have rank >= 2.");
        }

        int M = shapeA[shapeA.length - 2];
        int K = shapeA[shapeA.length - 1];
        int Kb = shapeB[shapeB.length - 2];
        int P = shapeB[shapeB.length - 1];

        if (K != Kb) {
            throw new IllegalArgumentException("Incompatible inner dims for matmul: K != Kb (" + K + " != " + Kb + ")");
        }

        int aBatchRank = shapeA.length - 2;
        int bBatchRank = shapeB.length - 2;
        int maxBatchRank = Math.max(aBatchRank, bBatchRank);

        int[] aBatch = new int[maxBatchRank];
        int[] bBatch = new int[maxBatchRank];

        for (int i = 0; i < maxBatchRank; ++i) {
            int ai = i - (maxBatchRank - aBatchRank);
            int bi = i - (maxBatchRank - bBatchRank);
            aBatch[i] = (ai >= 0) ? shapeA[ai] : 1;
            bBatch[i] = (bi >= 0) ? shapeB[bi] : 1;
        }

        int[] outBatch = new int[maxBatchRank];
        long batchCountLong = 1;

        for (int i = 0; i < maxBatchRank; ++i) {
            int da = aBatch[i];
            int db = bBatch[i];

            if (da == db || da == 1 || db == 1) {
                outBatch[i] = Math.max(da, db);
            } else {

                throw new IllegalArgumentException("Cannot broadcast batch dimension: " + Arrays.toString(aBatch) +
                    " vs " + Arrays.toString(bBatch));
            }

            batchCountLong *= outBatch[i];

            if (batchCountLong > Integer.MAX_VALUE) {
                throw new IllegalArgumentException("Batch size too large");
            }
        }

        int batchCount = (int) batchCountLong;

        int[] outShape = new int[maxBatchRank + 2];
        System.arraycopy(outBatch, 0, outShape, 0, maxBatchRank);

        outShape[maxBatchRank] = M;
        outShape[maxBatchRank + 1] = P;

        GpuTensor result = new GpuTensor(device, outShape);

        int[] offsetsA = new int[batchCount];
        int[] offsetsB = new int[batchCount];
        int[] offsetsC = new int[batchCount];

        for (int batch = 0; batch < batchCount; batch++) {
            int remaining = batch;

            for (int axis = maxBatchRank - 1; axis >= 0; axis--) {
                int index = remaining % outBatch[axis];
                remaining /= outBatch[axis];

                if (aBatch[axis] != 1) {
                    offsetsA[batch] += index * strides[axis + aBatchRank - maxBatchRank];
                }

                if (bBatch[axis] != 1) {
                    offsetsB[batch] += index * B.strides[axis + bBatchRank - maxBatchRank];
                }
            }

            offsetsC[batch] = batch * M * P;
        }

        try (GpuContext.QueueHandle qh = GpuContext.getOrCreateQueue(device)) {
            ComputeSize globalSize = new ComputeSize(roundUp(M), roundUp(P), Math.max(1, batchCount));
            ComputeSize localSize = new ComputeSize(TILE_SIZE, TILE_SIZE, 1);

            if (batchCount == 1 && maxBatchRank == 0) {
                TensorKey stridesAKey = new TensorKey(Usage.OTHER, strides);
                TensorKey stridesBKey = new TensorKey(Usage.OTHER, B.strides);

                ComputeBuffer stridesA = device.acquire(stridesAKey, () -> device.createBuffer(strides));
                ComputeBuffer stridesB = device.acquire(stridesBKey, () -> device.createBuffer(B.strides));

                KernelFactory.create(device, "matmul")
                    .buffer(dataBuffer)
                    .buffer(B.dataBuffer)
                    .buffer(result.dataBuffer)
                    .buffer(stridesA)
                    .buffer(stridesB)
                    .intVal(M)
                    .intVal(K)
                    .intVal(P)
                    .launch(qh.queue(), globalSize, localSize);
            } else {

                TensorKey memoryAKey = new TensorKey(Usage.OTHER, offsetsA);
                TensorKey memoryBKey = new TensorKey(Usage.OTHER, offsetsB);
                TensorKey memoryCKey = new TensorKey(Usage.OTHER, offsetsC);

                ComputeBuffer memoryA = device.acquire(memoryAKey, () -> device.createBuffer(offsetsA));
                ComputeBuffer memoryB = device.acquire(memoryBKey, () -> device.createBuffer(offsetsB));
                ComputeBuffer memoryC = device.acquire(memoryCKey, () -> device.createBuffer(offsetsC));

                KernelFactory.create(device, "matmul_batched")
                    .buffer(dataBuffer)
                    .buffer(B.dataBuffer)
                    .buffer(result.dataBuffer)
                    .buffer(memoryA)
                    .buffer(memoryB)
                    .buffer(memoryC)
                    .intVal(M)
                    .intVal(K)
                    .intVal(P)
                    .intVal(batchCount)
                    .intVal(strides[aBatchRank])
                    .intVal(strides[aBatchRank + 1])
                    .intVal(B.strides[bBatchRank])
                    .intVal(B.strides[bBatchRank + 1])
                    .launch(qh.queue(), globalSize, localSize);
            }
        } catch (Throwable e) {

            throw new RuntimeException("Failed to launch matmul kernel", e);
        }

        return result;
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public Tensor sum(int dim, boolean keepDim) {
        if (usesGrad()) {
            return forward(new SumOperation(dim, keepDim));
        }
        dim = Commons.mod(dim, shape.length);

        if (dim < 0 || dim >= shape.length) {
            throw new IllegalArgumentException("Dimension " + dim + " out of bounds for tensor of shape " + Arrays.toString(shape));
        }

        int[] newShape = Tensors.computeNewShape(shape, dim, keepDim);
        int reducedSize = shape[dim];

        int outerSize = 1;

        for (int i = 0; i < dim; i++) {
            outerSize *= shape[i];
        }

        int innerSize = 1;

        for (int i = dim + 1; i < shape.length; i++) {
            innerSize *= shape[i];
        }

        GpuTensor result = new GpuTensor(device, newShape);
        result.setAutogradContext(autogradContext);

        try (GpuContext.QueueHandle qh = GpuContext.getOrCreateQueue(device)) {
            ComputeSize globalSize = new ComputeSize(Math.max(1, outerSize), Math.max(1, innerSize), 1);
            ComputeSize localSize = new ComputeSize(TILE_SIZE, TILE_SIZE, 1);

            KernelFactory.create(device, "sum_along_dim")
                .buffer(dataBuffer)
                .buffer(result.dataBuffer)
                .intVal(outerSize)
                .intVal(reducedSize)
                .intVal(innerSize)
                .launch(qh.queue(), globalSize, localSize);
        } catch (Throwable e) {

            throw new RuntimeException("Failed to launch sum_along_dim kernel", e);
        }

        return result;
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public Tensor reshape(int... newShape) {
        if (usesGrad()) return forward(new ReshapeOperation(newShape));

        int newSize = Tensors.computeSize(newShape);

        if (newSize != size) {
            throw new IllegalArgumentException(
                "The total new dimension (" + newSize + ") does not match the current dimension (" + size + ")"
            );
        }

        if (!Arrays.equals(strides, Tensors.computeStrides(shape))) {
            return this.copy().reshape(newShape);
        }

        return new GpuTensor(this, newShape);
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public Tensor concat(Tensor other) {
        if (usesGrad() || other.usesGrad()) return forward(new ConcatOperation(-1), other);

        if (!(other instanceof GpuTensor)) {
            other = other.to(device);
        }

        GpuTensor B = (GpuTensor) other;

        if (shape.length != B.shape.length) {
            throw new IllegalArgumentException("Concatenation is only supported for tensors with the same number of dimensions.");
        }

        for (int i = 0; i < shape.length - 1; i++) {

            if (shape[i] != B.shape[i]) {
                throw new IllegalArgumentException("Shapes must match on all dimensions except the last.");
            }
        }

        int rank = shape.length;
        int lastA = shape[rank - 1];
        int lastB = B.shape[rank - 1];
        int concatLast = lastA + lastB;

        int[] newShape = Arrays.copyOf(shape, rank);
        newShape[rank - 1] = concatLast;

        int outerSize =
                stream(shape, 0, rank - 1)
                .reduce(1, (a, b) -> a * b);

        GpuTensor result = new GpuTensor(device, newShape);

        try (GpuContext.QueueHandle qh = GpuContext.getOrCreateQueue(device)) {
            int workSize = Math.max(1, outerSize * concatLast);

            KernelFactory.create(device, "concat_last_dim")
                .buffer(this.dataBuffer)
                .buffer(B.dataBuffer)
                .buffer(result.dataBuffer)
                .intVal(outerSize)
                .intVal(lastA)
                .intVal(lastB)
                .intVal(concatLast)
                .launch(qh.queue(), workSize);
        } catch (Throwable e) {

            throw new RuntimeException("Failed to launch concat kernel", e);
        }

        return result;
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public Tensor concat(Tensor other, int dimension) {
        if (usesGrad() || other.usesGrad()) return forward(new ConcatOperation(dimension), other);

        if (!(other instanceof GpuTensor)) {
            other = other.to(device);
        }

        GpuTensor B = (GpuTensor) other;

        if (shape.length != B.shape.length) {
            throw new IllegalArgumentException("Tensors must have the same rank.");
        }

        int rank = rank();
        dimension = Math.floorMod(dimension, rank);

        if (dimension < 0 || dimension >= rank) {
            throw new IllegalArgumentException("Invalid dimension: " + dimension);
        }

        for (int i = 0; i < rank; i++) {

            if (i != dimension && shape[i] != B.shape[i]) {
                throw new IllegalArgumentException("Shapes must match in all dimensions except the concatenation one.");
            }
        }

        int[] newShape = Arrays.copyOf(shape, rank);
        newShape[dimension] += B.shape[dimension];

        int blockSize =
                stream(shape, dimension + 1, rank)
                .reduce(1, (a, b) -> a * b);

        int numBlocks =
                stream(shape, 0, dimension)
                .reduce(1, (a, b) -> a * b);

        int thisDim = shape[dimension];
        int otherDim = B.shape[dimension];

        GpuTensor result = new GpuTensor(device, newShape);

        int totalA = numBlocks * thisDim * blockSize;
        int totalB = numBlocks * otherDim * blockSize;

        try (GpuContext.QueueHandle qh = GpuContext.getOrCreateQueue(device)) {
            KernelFactory.create(device, "concat_copy_a")
                .buffer(this.dataBuffer)
                .buffer(result.dataBuffer)
                .intVal(numBlocks)
                .intVal(thisDim)
                .intVal(otherDim)
                .intVal(blockSize)
                .launch(qh.queue(), Math.max(1, totalA));

            KernelFactory.create(device, "concat_copy_b")
                .buffer(B.dataBuffer)
                .buffer(result.dataBuffer)
                .intVal(numBlocks)
                .intVal(thisDim)
                .intVal(otherDim)
                .intVal(blockSize)
                .launch(qh.queue(), Math.max(1, totalB));
        } catch (Throwable e) {

            throw new RuntimeException("Failed to launch concat kernel", e);
        }

        return result;
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public Tensor slice(Range... ranges) {
        if (usesGrad()) return forward(new SliceOperation(ranges));

        if (ranges.length > shape.length) {
            throw new IllegalArgumentException("Too many ranges specified");
        }

        int[] newShape = new int[shape.length];

        for (int i = 0; i < shape.length; i++) {

            if (i < ranges.length && ranges[i] != null) {
                newShape[i] = ranges[i].size(shape[i]);
            } else {

                newShape[i] = shape[i];
            }
        }

        GpuTensor result = new GpuTensor(device, newShape);

        int[] starts = new int[shape.length];
        int[] steps = new int[shape.length];

        for (int i = 0; i < shape.length; i++) {
            Range range = i < ranges.length ? ranges[i] : null;
            starts[i] = range == null ? 0 : range.start(shape[i]);
            steps[i] = range == null ? 1 : range.step();
        }

        TensorKey shapeKey = new TensorKey(Usage.OTHER, newShape);
        TensorKey startKey = new TensorKey(Usage.OTHER, starts);
        TensorKey stepKey = new TensorKey(Usage.OTHER, steps);

        ComputeBuffer memoryShape = device.acquire(shapeKey, () -> device.createBuffer(newShape));
        ComputeBuffer memoryStart = device.acquire(startKey, () -> device.createBuffer(starts));
        ComputeBuffer memoryStep = device.acquire(stepKey, () -> device.createBuffer(steps));

        try (GpuContext.QueueHandle qh = GpuContext.getOrCreateQueue(device)) {
            int workSize = Math.max(1, result.elements());

            KernelFactory.create(device, "slice")
                .buffer(this.dataBuffer)
                .buffer(result.dataBuffer)
                .buffer(this.stridesBuffer)
                .buffer(result.stridesBuffer)
                .buffer(memoryShape)
                .buffer(memoryStart)
                .buffer(memoryStep)
                .intVal(rank())
                .launch(qh.queue(), workSize);
        } catch (Throwable e) {

            throw new RuntimeException("Failed to launch slice kernel", e);
        }

        return result;
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public Tensor layerNorm(Tensor weight, Tensor bias, double epsilon) {
        if (usesGrad() || weight.usesGrad() || bias.usesGrad() || rank() < 2 || rank() > 3 || transposed
            || !(weight instanceof GpuTensor scale) || !(bias instanceof GpuTensor shift)
            || scale.device != device || shift.device != device || weight.rank() != 1 || bias.rank() != 1
            || !Arrays.equals(strides, Tensors.computeStrides(shape)) || scale.strides[0] != 1 || shift.strides[0] != 1
            || size == 0 || weight.elements() != shapeAt(-1) || bias.elements() != shapeAt(-1)) {
            return super.layerNorm(weight, bias, epsilon);
        }

        int width = shapeAt(-1);
        GpuTensor result = new GpuTensor(device, shape);
        KernelFactory.create(device, "affine_layer_norm")
            .buffer(dataBuffer)
            .buffer(scale.dataBuffer)
            .buffer(shift.dataBuffer)
            .buffer(result.dataBuffer)
            .intVal(width)
            .floatVal((float) epsilon)
            .launch(device.queue(), new ComputeSize(size / width * 128, 1, 1), new ComputeSize(128, 1, 1));

        return result;
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public Tensor layerNormHere(double epsilon) {
        int rank = shape.length;
        int featuresSize = shape[rank - 1];
        int batchSize = 1;

        for (int i = 0; i < rank - 1; i++) {
            batchSize *= shape[i];
        }

        try (GpuContext.QueueHandle qh = GpuContext.getOrCreateQueue(device)) {
            int workSize = Math.max(1, batchSize);

            KernelFactory.create(device, "layer_norm")
                .buffer(this.dataBuffer)
                .buffer(this.dataBuffer)
                .intVal(featuresSize)
                .intVal(batchSize)
                .floatVal((float) epsilon)
                .launch(qh.queue(), workSize);
        } catch (Throwable e) {

            throw new RuntimeException("Failed to launch layer_norm kernel", e);
        }

        return this;
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public float[] data() {
        awaitQueue();
        float[] buffer = new float[size];
        readBuffer(dataBuffer, buffer);
        return buffer;
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public Tensor set(float value, int... indices) {
        awaitQueue();

        int offset = linearIndex(indices);
        float[] buffer = new float[size];

        readBuffer(dataBuffer, buffer);
        buffer[offset] = value;
        writeBuffer(dataBuffer, buffer);
        return this;
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public int elements() {
        return size;
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public Tensor softmax(double temperature) {
        if (usesGrad()) return forward(new SoftmaxOperation(temperature));

        GpuTensor result = new GpuTensor(device, shape);

        int rank = shape.length;
        int lastDim = shape[shape.length - 1];
        int rows = size / lastDim;
        int lastStride = strides[rank - 1];

        int[] rowOffsets = new int[rows];

        if (rows > 1) {
            int outerRank = rank - 1;
            int acc = 1;
            int[] outerStrides = new int[outerRank];

            for (int d = outerRank - 1; d >= 0; d--) {
                outerStrides[d] = acc;
                acc *= shape[d];
            }

            for (int row = 0; row < rows; row++) {
                int base = 0;

                for (int d = 0; d < outerRank; d++) {
                    int idx = (row / outerStrides[d]) % shape[d];
                    base += idx * strides[d];
                }

                rowOffsets[row] = base;
            }
        }

        TensorKey rowOffsetsKey = new TensorKey(Usage.OTHER, rowOffsets);
        ComputeBuffer rowOffsetsBuffer = device.acquire(rowOffsetsKey, () -> device.createBuffer(rowOffsets));

        try (GpuContext.QueueHandle qh = GpuContext.getOrCreateQueue(device)) {
            int workSize = Math.max(1, rows);
            KernelFactory.create(device, "softmax_last_dim")
                .buffer(dataBuffer)
                .buffer(result.dataBuffer)
                .buffer(rowOffsetsBuffer)
                .intVal(lastStride)
                .intVal(rows)
                .intVal(lastDim)
                .floatVal((float) temperature)
                .launch(qh.queue(), workSize);
        } catch (Throwable e) {

            throw new RuntimeException("Failed to launch softmax kernel", e);
        }

        return result;
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public Tensor convolve(Tensor other) {
        return convolve(other, 1);
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public Tensor convolve(Tensor other, int stride) {
        if (usesGrad() || other.usesGrad()) return forward(new ConvolveOperation(stride), other);

        if (stride <= 0) {
            throw Commons.illegalArgument("Stride must be > 0. Got: %s", stride);
        }

        if (!(other instanceof GpuTensor K)) {
            return convolve(other.to(device), stride);
        }

        Tensor input4 = this;
        Tensor kernel4 = K;

        while (input4.rank() < 4) input4 = input4.unsqueeze();

        while (kernel4.rank() < 4) kernel4 = kernel4.unsqueeze();

        GpuTensor A = (GpuTensor) input4;
        GpuTensor B = (GpuTensor) kernel4;

        int[] aShape = A.shape;
        int[] bShape = B.shape;

        int[] aStdStrides = Tensors.computeStrides(aShape);
        int[] bStdStrides = Tensors.computeStrides(bShape);
        boolean contiguousA = Arrays.equals(A.strides, aStdStrides);
        boolean contiguousB = Arrays.equals(B.strides, bStdStrides);

        if (!contiguousA || !contiguousB) {
            return Tensors.convolve(A.to(null), B.to(null), stride).to(device);
        }

        int batch = aShape[0];
        int inChannels = aShape[1];
        int inHeight = aShape[2];
        int inWidth = aShape[3];

        int numFilters = bShape[0];
        int kernelChannels = bShape[1];
        int kernelHeight = bShape[2];
        int kernelWidth = bShape[3];

        if (inChannels != kernelChannels) {
            throw Commons.illegalArgument(
                "Convolution channel mismatch: input channels %s, kernel channels %s", inChannels, kernelChannels
            );
        }

        int outHeight = (inHeight - kernelHeight) / stride + 1;
        int outWidth = (inWidth - kernelWidth) / stride + 1;

        if (outHeight <= 0 || outWidth <= 0) {
            throw Commons.illegalArgument(
                "Invalid convolution output shape: [%s, %s]", outHeight, outWidth
            );
        }

        GpuTensor out = new GpuTensor(device, new int[] { batch, numFilters, outHeight, outWidth });

        try (GpuContext.QueueHandle qh = GpuContext.getOrCreateQueue(device)) {
            String kernel = "conv2d_nchw_shared";
            int tile = 16;

            ComputeSize localSize = new ComputeSize(tile, tile, 1);
            ComputeSize globalSize;

            int groupsX = (outWidth + tile - 1) / tile;
            int groupsY = (outHeight + tile - 1) / tile;
            int groupsZ = batch * numFilters;

            globalSize = new ComputeSize(
                groupsX * tile,
                groupsY * tile,
                groupsZ
            );

            KernelFactory.create(device, kernel)
                .buffer(A.dataBuffer)
                .buffer(B.dataBuffer)
                .buffer(out.dataBuffer)
                .intVal(batch)
                .intVal(inChannels)
                .intVal(inHeight)
                .intVal(inWidth)
                .intVal(numFilters)
                .intVal(kernelHeight)
                .intVal(kernelWidth)
                .intVal(stride)
                .intVal(outHeight)
                .intVal(outWidth)
                .launch(qh.queue(), globalSize, localSize);
        } catch (Throwable e) {

            throw new RuntimeException("Failed to launch convolution kernel", e);
        }

        return out;
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public Tensor broadcast(int[] targetShape) {
        if (usesGrad()) return forward(new BroadcastOperation(targetShape.clone()));

        if (Arrays.equals(shape, targetShape)) {
            return this;
        }

        int targetRank = targetShape.length;
        int srcRank = shape.length;

        if (targetRank < srcRank) {
            throw new IllegalArgumentException(
                "Cannot broadcast: target rank " + targetRank + " is smaller than source rank " + srcRank
            );
        }

        int[] alignedSrcShape = new int[targetRank];
        int[] alignedSrcStrides = new int[targetRank];
        int[] targetFlatStrides = Tensors.computeStrides(targetShape);

        int pad = targetRank - srcRank;

        for (int i = 0; i < pad; i++) {
            alignedSrcShape[i] = 1;
            alignedSrcStrides[i] = 0;
        }

        for (int i = 0; i < srcRank; i++) {
            alignedSrcShape[pad + i] = shape[i];
            alignedSrcStrides[pad + i] = strides[i];
        }

        for (int d = 0; d < targetRank; d++) {

            if (alignedSrcShape[d] > targetShape[d]) {
                throw new IllegalArgumentException(
                    "Cannot broadcast: source dimension " + alignedSrcShape[d] +
                    " > target dimension " + targetShape[d] + " at axis " + d
                );
            }
        }

        GpuTensor out = new GpuTensor(device, targetShape);
        int totalElements = out.elements();

        TensorKey targetShapeKey = new TensorKey(Usage.OTHER, targetShape);
        TensorKey targetFlatStridesKey = new TensorKey(Usage.OTHER, targetFlatStrides);
        TensorKey alignedSrcShapeKey = new TensorKey(Usage.OTHER, alignedSrcShape);
        TensorKey alignedSrcStridesKey = new TensorKey(Usage.OTHER, alignedSrcStrides);

        ComputeBuffer targetShapeBuffer = device.acquire(targetShapeKey, () -> device.createBuffer(targetShape));
        ComputeBuffer targetFlatStridesBuffer = device.acquire(targetFlatStridesKey, () -> device.createBuffer(targetFlatStrides));
        ComputeBuffer alignedSrcShapeBuffer = device.acquire(alignedSrcShapeKey, () -> device.createBuffer(alignedSrcShape));
        ComputeBuffer alignedSrcStridesBuffer = device.acquire(alignedSrcStridesKey, () -> device.createBuffer(alignedSrcStrides));

        try (GpuContext.QueueHandle qh = GpuContext.getOrCreateQueue(device)) {
            KernelFactory.create(device, "broadcast_to")
                .buffer(dataBuffer)
                .buffer(out.dataBuffer)
                .buffer(targetShapeBuffer)
                .buffer(targetFlatStridesBuffer)
                .buffer(alignedSrcShapeBuffer)
                .buffer(alignedSrcStridesBuffer)
                .intVal(targetRank)
                .intVal(totalElements)
                .launch(qh.queue(), Math.max(1, totalElements));
        } catch (Throwable e) {

            throw new RuntimeException("Failed to launch broadcast kernel", e);
        }

        return out;
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public Tensor copy() {
        GpuTensor result = new GpuTensor(device, shape);

        if (!transposed) {
            copyBuffer(dataBuffer, result.dataBuffer, device.queue());
            return result;
        }

        TensorKey stridesKey = new TensorKey(Usage.OTHER, strides);
        TensorKey shapeKey = new TensorKey(Usage.OTHER, shape);

        ComputeBuffer stridesBuffer = device.acquire(stridesKey, () -> device.createBuffer(strides));
        ComputeBuffer shapeBuffer = device.acquire(shapeKey, () -> device.createBuffer(shape));

        try (GpuContext.QueueHandle qh = GpuContext.getOrCreateQueue(device)) {
            KernelFactory.create(device, "copy_strided")
                .buffer(dataBuffer)
                .buffer(result.dataBuffer)
                .buffer(stridesBuffer)
                .buffer(shapeBuffer)
                .intVal(shape.length)
                .intVal(size)
                .launch(qh.queue(), Math.max(1, size));
        } catch (Throwable e) {

            throw new RuntimeException("Failed to copy tensor on the device", e);
        }

        return result;
    }

    private float[] contiguousData() {
        float[] raw = data();

        if (Arrays.equals(strides, Tensors.computeStrides(shape))) {
            return raw;
        }

        float[] contiguous = new float[size];
        int rank = shape.length;
        int[] indices = new int[rank];

        for (int linear = 0; linear < size; linear++) {
            int offset = 0;

            for (int d = 0; d < rank; d++) {
                offset += indices[d] * strides[d];
            }

            contiguous[linear] = raw[offset];

            for (int d = rank - 1; d >= 0; d--) {

                if (++indices[d] < shape[d]) {
                    break;
                }

                indices[d] = 0;
            }
        }

        return contiguous;
    }

    private static ComputeBuffer unsupportedRawBuffer() {
        throw new UnsupportedOperationException(
            "Raw native memory handles are not available in the Silicon GPU backend"
        );
    }

    private void awaitQueue() {
        try {
            device.queue().await();
        } catch (SiliconException exception) {
            throw new RuntimeException("Failed to await Silicon queue", exception);
        }
    }

    private static void readBuffer(ComputeBuffer source, float[] destination) {
        try {
            source.get(destination);
        } catch (SiliconException exception) {
            throw new RuntimeException("Failed to read Silicon buffer", exception);
        }
    }

    private static void writeBuffer(ComputeBuffer target, float[] source) {
        try {
            target.write(source);
        } catch (SiliconException exception) {
            throw new RuntimeException("Failed to write Silicon buffer", exception);
        }
    }

    private static void copyBuffer(ComputeBuffer source, ComputeBuffer target) {
        try {
            source.copyInto(target);
        } catch (SiliconException exception) {
            throw new RuntimeException("Failed to copy Silicon buffer", exception);
        }
    }

    private static void copyBuffer(ComputeBuffer source, ComputeBuffer target, org.silicon.api.kernel.ComputeQueue queue) {
        try {
            source.copyInto(target, queue);
        } catch (SiliconException exception) {
            throw new RuntimeException("Failed to copy Silicon buffer", exception);
        }
    }
}
