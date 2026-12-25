package org.brain4j.math.operations;

import org.brain4j.math.Tensors;
import org.brain4j.math.tensor.Tensor;

/**
 * Computes CPU convolutions with the matrix multiplication provider.
 * Each image is lowered separately to bound temporary storage.
 */
public class ParallelConvolve {

    /**
     * Convolve with unit stride.
     *
     * @param a input tensor
     * @param b filter tensor
     * @return convolution result
     */
    public static Tensor convolve(Tensor a, Tensor b) {
        return convolve(a, b, 1);
    }

    /**
     * Convolve with the given stride.
     *
     * @param a input tensor
     * @param b filter tensor
     * @param stride step between filter positions, must be positive
     * @return convolution result
     */
    public static Tensor convolve(Tensor a, Tensor b, int stride) {
        if (stride <= 0) {
            throw new IllegalArgumentException("Stride must be > 0. Got: " + stride);
        }

        while (a.rank() < 4) {
            a = a.unsqueeze();
        }

        while (b.rank() < 4) {
            b = b.unsqueeze();
        }

        if (a.rank() != 4 || b.rank() != 4 || a.shapeAt(1) != b.shapeAt(1)) {
            throw new IllegalArgumentException("Expected NCHW images and filters with matching input channels");
        }

        int batch = a.shapeAt(0);
        int numFilters = b.shapeAt(0);
        int filterHeight = b.shapeAt(2);
        int filterWidth = b.shapeAt(3);

        if (filterHeight <= 0 || filterWidth <= 0 || filterHeight > a.shapeAt(2) || filterWidth > a.shapeAt(3)) {
            throw new IllegalArgumentException("Expected a kernel that fits the image");
        }

        int outHeight = (a.shapeAt(2) - filterHeight) / stride + 1;
        int outWidth = (a.shapeAt(3) - filterWidth) / stride + 1;
        Tensor output = Tensors.zeros(batch, numFilters, outHeight, outWidth);
        Tensor filters = b.reshape(numFilters, a.shapeAt(1) * filterHeight * filterWidth);

        for (int image = 0; image < batch; image++) {
            Tensor patches = Tensors.im2col(a, image, filterHeight, filterWidth, stride);
            float[] result = filters.matmul(patches).data();
            System.arraycopy(result, 0, output.data(), image * result.length, result.length);
        }

        return output;
    }
}
