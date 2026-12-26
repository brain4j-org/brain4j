package org.brain4j.math.tensor.impl;

import java.util.Arrays;

import org.brain4j.math.Tensors;
import org.brain4j.math.broadcast.TensorBroadcast;
import org.brain4j.math.gpu.device.Device;
import org.brain4j.math.gpu.device.DeviceUtils;
import org.brain4j.math.operations.ParallelTranspose;
import org.brain4j.math.operations.matmul.MatmulProvider;
import org.brain4j.math.operations.matmul.impl.NormalMatMulProvider;
import org.brain4j.math.operations.matmul.impl.SIMDMatMulProvider;
import org.brain4j.math.tensor.Shape;
import org.brain4j.math.tensor.Tensor;
import org.brain4j.math.tensor.autograd.impl.MatMulOperation;
import org.brain4j.math.tensor.autograd.impl.TransposeOperation;

/**
 * Stores tensor data in heap memory. Use it for CPU execution with SIMD or
 * scalar matmul kernels.
 */
public class CpuTensor extends BaseTensor {

    private static final MatmulProvider matmulProvider;

    static {
        if (DeviceUtils.isSimdAvailable()) {
            matmulProvider = new SIMDMatMulProvider();
        } else {
            System.err.println("The Vector incubator API is not available. It's recommended to use for better performance.");
            System.err.println("For more information consult this guide: https://github.com/brain4j-org/brain4j/wiki/Using-SIMD");

            matmulProvider = new NormalMatMulProvider();
        }
    }

    /**
     * Create a CPU tensor with the given shape.
     *
     * @param shape tensor shape
     * @param data initial data, or empty for zeros
     */
    public CpuTensor(Shape shape, float... data) {
        if (data.length == 0) {
            data = new float[Tensors.computeSize(shape.dims())];
        }

        this.data = data;
        this.shape = shape.dims();
        this.strides = Tensors.computeStrides(shape.dims());
    }

    /**
     * Create a CPU tensor with explicit strides.
     *
     * @param shape tensor shape
     * @param strides stride per dimension
     * @param data initial data, or empty for zeros
     */
    public CpuTensor(Shape shape, int[] strides, float... data) {
        if (data.length == 0) {
            data = new float[Tensors.computeSize(shape.dims())];
        }

        this.data = data;
        this.shape = shape.dims();
        this.strides = strides;
    }

    /**
     * Creates a view without gradient tracking. Writes to the shared buffer affect both tensors until either replaces it.
     *
     * @return the detached view
     */
    public CpuTensor detach() {
        CpuTensor view = new CpuTensor(Shape.of(shape), strides.clone(), data);
        view.transposed = transposed;
        return view;
    }

    /**
     * Copies each matrix into column-major storage for reuse as the right operand of {@link #matmul(Tensor)}.
     *
     * @return an independent matrix batch with the same logical shape
     * @throws IllegalArgumentException if this tensor has fewer than two axes
     */
    public CpuTensor packedCopy() {
        if (rank() < 2) {
            throw new IllegalArgumentException("Packing requires at least two axes");
        }

        if (transposed) {
            CpuTensor copy = detach();
            copy.data = data.clone();
            return copy;
        }

        CpuTensor columns = (CpuTensor) detach().transpose();
        return (CpuTensor) columns.copy().transpose();
    }

    /**
     * Returns the mutable backing array without materializing a transpose. Use {@link #strides()} to index it.
     *
     * @return the backing array in storage order
     */
    public float[] matrixData() {
        return data;
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public Tensor layerNorm(Tensor weight, Tensor bias, double epsilon) {
        if (usesGrad() || weight.usesGrad() || bias.usesGrad() || rank() < 2 || rank() > 3 || transposed
            || !(weight instanceof CpuTensor) || !(bias instanceof CpuTensor)
            || weight.rank() != 1 || bias.rank() != 1 || shapeAt(-1) <= 0
            || weight.elements() != shapeAt(-1) || bias.elements() != shapeAt(-1)) {
            return super.layerNorm(weight, bias, epsilon);
        }

        int width = shapeAt(-1);
        float[] scale = weight.data();
        float[] shift = bias.data();
        float[] output = new float[data.length];

        for (int row = 0; row < data.length; row += width) {
            float sum = 0;

            for (int i = 0; i < width; i++) {
                sum += data[row + i];
            }

            float mean = sum / width;
            float squared = 0;

            for (int i = 0; i < width; i++) {
                float centered = data[row + i] - mean;
                squared += centered * centered;
                output[row + i] = centered;
            }

            float deviation = (float) Math.sqrt(squared / width + (float) epsilon);

            for (int i = 0; i < width; i++) {
                output[row + i] = output[row + i] / deviation * scale[i] + shift[i];
            }
        }

        return new CpuTensor(shape(), output);
    }

    /** {@inheritDoc} */
    @Override
    public int elements() {
        return data.length;
    }

    /** {@inheritDoc} */
    @Override
    public float get(int... indices) {
        return data[linearIndex(indices)];
    }

    /**
     * {@inheritDoc}
     *
     * Materializing a transpose replaces the array returned by earlier calls to {@link #matrixData()}.
     */
    @Override
    public float[] data() {
        if (transposed) {
            materialize();
        }

        return data;
    }

    private synchronized void materialize() {
        if (transposed) {
            data = contiguousData();
            strides = Tensors.computeStrides(shape);
            transposed = false;
        }
    }

    /** {@inheritDoc} */
    @Override
    public Tensor transpose(int dim1, int dim2) {
        if (usesGrad()) {
            return forward(new TransposeOperation(dim1, dim2));
        }

        int rank = shape.length;

        if (rank == 1) {
            return reshape(1, elements());
        }

        boolean matrixAxes = Math.min(dim1, dim2) == rank - 2 && Math.max(dim1, dim2) == rank - 1;

        if (matrixAxes && (transposed || Arrays.equals(strides, Tensors.computeStrides(shape)))) {
            return super.transpose(dim1, dim2);
        }

        // Permutations involving batch axes retain the contiguous layout expected by reshape and slice.
        float[] source = data();
        int[] newShape = shape.clone();

        int rows = shape[dim1];
        int cols = shape[dim2];

        newShape[dim1] = cols;
        newShape[dim2] = rows;

        BaseTensor result = (BaseTensor) Tensors.create(newShape);

        int bound = 1 << 10;

        if (elements() >= bound) {
            ParallelTranspose.transpose(this, result, dim1, dim2);
            return result;
        }

        int[] srcStride = this.strides;
        int[] dstStride = result.strides;
        int[] loopShape = result.shape;

        int[] destToSrc = new int[rank];

        for (int d = 0; d < rank; d++) {
            destToSrc[d] = d;
        }

        destToSrc[dim1] = dim2;
        destToSrc[dim2] = dim1;

        transposeRecursive(
            source, result.data,
            loopShape, srcStride, dstStride, destToSrc,
            0, 0, 0
        );

        return result;
    }

    private void transposeRecursive(
        float[] src, float[] dst,
        int[] loopShape,
        int[] srcStride, int[] dstStride,
        int[] destToSrc,
        int dim, int srcOffset, int dstOffset
    ) {
        if (dim == loopShape.length) {
            dst[dstOffset] = src[srcOffset];
            return;
        }

        int sStride = srcStride[destToSrc[dim]];
        int dStride = dstStride[dim];
        int extent = loopShape[dim];

        int s = srcOffset;
        int d = dstOffset;

        for (int i = 0; i < extent; i++) {
            transposeRecursive(src, dst, loopShape, srcStride, dstStride, destToSrc,
                dim + 1, s, d);
            s += sStride;
            d += dStride;
        }
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public Tensor to(Object device) {
        switch (device) {
            case null -> {
                return this;
            }
            case Device legacyDevice -> {
                GpuTensor result = new GpuTensor(legacyDevice, shape, contiguousData());
                result.setAutogradContext(autogradContext);
                return result;
            }
            default -> throw new IllegalStateException("Unexpected value: " + device);
        }
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public Tensor addHere(Tensor other) {
        if (!(other instanceof CpuTensor)) {
            return addHere(other.to(null));
        }

        return TensorBroadcast.add(this, other);
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public Tensor addHere(double value) {
        float[] values = data();

        for (int i = 0; i < values.length; i++) {
            values[i] += (float) value;
        }

        return this;
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public Tensor subHere(Tensor other) {
        if (!(other instanceof CpuTensor)) {
            return subHere(other.to(null));
        }

        return TensorBroadcast.sub(this, other);
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public Tensor subHere(double value) {
        float[] values = data();

        for (int i = 0; i < values.length; i++) {
            values[i] -= (float) value;
        }

        return this;
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public Tensor mulHere(Tensor other) {
        if (!(other instanceof CpuTensor)) {
            return mulHere(other.to(null));
        }

        return TensorBroadcast.mul(this, other);
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public Tensor mulHere(double value) {
        float[] values = data();

        for (int i = 0; i < values.length; i++) {
            values[i] *= (float) value;
        }

        return this;
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public Tensor divHere(Tensor other) {
        if (!(other instanceof CpuTensor)) {
            return divHere(other.to(null));
        }

        return TensorBroadcast.div(this, other);
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public Tensor divHere(double value) {
        float[] values = data();

        for (int i = 0; i < values.length; i++) {
            values[i] /= (float) value;
        }

        return this;
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public Tensor powHere(Tensor other) {
        if (!(other instanceof CpuTensor)) {
            return powHere(other.to(null));
        }

        return TensorBroadcast.pow(this, other);
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public Tensor powHere(double value) {
        float[] values = data();

        for (int i = 0; i < values.length; i++) {
            values[i] = (float) Math.pow(values[i], value);
        }

        return this;
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public Tensor sqrtHere() {
        float[] values = data();

        for (int i = 0; i < values.length; i++) {
            values[i] = (float) Math.sqrt(values[i]);
        }

        return this;
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public Tensor matmul(Tensor other) {
        if (usesGrad() || other.usesGrad()) {
            return forward(new MatMulOperation(), other);
        }

        int[] shapeA = this.shape;
        int[] shapeB = other.shape().dims();

        if (shapeA.length < 2 || shapeB.length < 2) {
            throw new IllegalArgumentException("Matrix multiplication requires at least 2D tensors!");
        }

        int rankA = shapeA.length;
        int rankB = shapeB.length;

        int m = shapeA[rankA - 2];
        int n = shapeA[rankA - 1];

        int k = shapeB[rankB - 2];
        int p = shapeB[rankB - 1];

        if (n != k) {
            throw new IllegalArgumentException("Inner dimensions must match: " + n + " != " + k +
                ". A: " + Arrays.toString(shapeA) + ", B: " + Arrays.toString(shapeB));
        }

        int rank = Math.max(rankA, rankB);
        int[] resultShape = new int[rank];
        resultShape[rank - 2] = m;
        resultShape[rank - 1] = p;

        for (int i = 0; i < rank - 2; i++) {
            int axisA = i + rankA - rank;
            int axisB = i + rankB - rank;
            int dimA = axisA < 0 ? 1 : shapeA[axisA];
            int dimB = axisB < 0 ? 1 : shapeB[axisB];

            if (dimA != dimB && dimA != 1 && dimB != 1) {
                throw new IllegalArgumentException(
                    "Cannot broadcast batch dimensions: " + dimA + " vs " + dimB + " at batch dim index " + i
                );
            }

            resultShape[i] = dimA == 1 ? dimB : dimA;
        }

        long size = 1;

        for (int dim : resultShape) {
            size *= dim;

            if (size > Integer.MAX_VALUE) {
                throw new IllegalArgumentException("Matmul output exceeds the CPU array size limit");
            }
        }

        Tensor result = new CpuTensor(Shape.of(resultShape));

        matmulProvider.multiply(this, other, result);

        return result;
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public Tensor copy() {
        if (transposed) {
            return new CpuTensor(Shape.of(shape), contiguousData());
        }

        return new CpuTensor(Shape.of(shape), strides.clone(), data.clone());
    }

    private float[] contiguousData() {
        return transposed ? ParallelTranspose.transposeMatrices(data, shapeAt(-1), shapeAt(-2)) : data.clone();
    }
}
