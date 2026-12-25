package org.brain4j.math.tensor.impl;

import org.brain4j.math.tensor.autograd.impl.MatMulOperation;
import org.brain4j.math.tensor.autograd.impl.TransposeOperation;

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
     * {@inheritDoc}
     */
    @Override
    public Tensor transpose() {
        int rank = shape.length;
        return transpose(rank - 2, rank - 1);
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public Tensor transpose(int dim1, int dim2) {
        if (usesGrad()) return forward(new TransposeOperation(dim1, dim2));

        // Transpose into contiguous memory because SIMD requires contiguous data.

        if (matmulProvider instanceof NormalMatMulProvider) {
            return super.transpose(dim1, dim2);
        }

        int rank = shape.length;

        if (rank == 1) {
            return reshape(1, elements());
        }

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
            this.data, result.data,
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
        for (int i = 0; i < data.length; i++) {
            data[i] += (float) value;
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
        for (int i = 0; i < data.length; i++) {
            data[i] -= (float) value;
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
        for (int i = 0; i < data.length; i++) {
            data[i] *= (float) value;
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
        for (int i = 0; i < data.length; i++) {
            data[i] /= (float) value;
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
        for (int i = 0; i < data.length; i++) {
            data[i] = (float) Math.pow(data[i], value);
        }
        
        return this;
    }
    
    /**
     * {@inheritDoc}
     */
    @Override
    public Tensor sqrtHere() {
        for (int i = 0; i < data.length; i++) {
            data[i] = (float) Math.sqrt(data[i]);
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

        int maxBatchDims = Math.max(rankA, rankB) - 2;
        int[] batchShape = new int[maxBatchDims];

        for (int i = 0; i < maxBatchDims; i++) {
            int dimA = (i < rankA - 2) ? shapeA[i + rankA - 2 - maxBatchDims] : 1;
            int dimB = (i < rankB - 2) ? shapeB[i + rankB - 2 - maxBatchDims] : 1;

            if (dimA != dimB && dimA != 1 && dimB != 1) {
                throw new IllegalArgumentException(
                    "Cannot broadcast batch dimensions: " + dimA + " vs " + dimB + " at batch dim index " + i
                );
            }

            batchShape[i] = Math.max(dimA, dimB);
        }

        int[] resultShape = new int[batchShape.length + 2];

        System.arraycopy(batchShape, 0, resultShape, 0, batchShape.length);

        resultShape[resultShape.length - 2] = m;
        resultShape[resultShape.length - 1] = p;

        Tensor result = new CpuTensor(Shape.of(resultShape));

        matmulProvider.multiply(this, other, result);

        return result;
    }
    
    /**
     * {@inheritDoc}
     */
    @Override
    public Tensor copy() {
        return new CpuTensor(Shape.of(shape), strides.clone(), data.clone());
    }

    private float[] contiguousData() {
        int size = elements();

        if (!transposed) {
            return Arrays.copyOf(data, size);
        }

        float[] contiguous = new float[size];

        for (int linear = 0; linear < size; linear++) {
            int[] indices = Tensors.unravelIndex(linear, shape);
            contiguous[linear] = get(indices);
        }

        return contiguous;
    }
}
