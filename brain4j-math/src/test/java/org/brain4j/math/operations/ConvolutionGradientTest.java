package org.brain4j.math.operations;

import org.junit.jupiter.api.Test;

import org.brain4j.math.Tensors;
import org.brain4j.math.tensor.Tensor;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

/**
 * Checks CPU convolution and its gradients against direct spatial accumulation.
 */
class ConvolutionGradientTest {

    @Test
    void propagatesThroughBothConvolutions() {
        Tensor input = Tensors.create(new int[] {2, 1, 2, 2}, 1, 2, 3, 4, 5, 6, 7, 8).withGrad();
        Tensor first = Tensors.create(new int[] {1, 1, 1, 1}, 2).withGrad();
        Tensor second = Tensors.create(new int[] {1, 1, 1, 1}, 3).withGrad();

        input.convolve(first).convolve(second).backward(Tensors.ones(2, 1, 2, 2));

        assertArrayEquals(new float[] {6, 6, 6, 6, 6, 6, 6, 6}, input.grad().data());
        assertArrayEquals(new float[] {108}, first.grad().data());
        assertArrayEquals(new float[] {72}, second.grad().data());
    }

    @Test
    void exposesPatchesAsColumnsBeforeAndAfterMaterialization() {
        Tensor image = Tensors.create(new int[] {1, 2, 3}, 1, 2, 3, 4, 5, 6);
        Tensor cols = Tensors.im2col(image, 2, 2);
        float[] accumulated = {1, 4, 3, 4, 10, 6};

        assertArrayEquals(new int[] {4, 2}, cols.shape().dims());
        assertArrayEquals(accumulated, Tensors.col2im(cols, 1, 2, 3, 2, 2).data());
        assertArrayEquals(new float[] {1, 2, 2, 3, 4, 5, 5, 6}, cols.data());
        assertArrayEquals(accumulated, Tensors.col2im(cols, 1, 2, 3, 2, 2).data());
    }

    @Test
    void accumulatesOverlappingPatchesAcrossChannelsAndBatches() {
        checkConvolution(1);
    }

    @Test
    void usesStrideInBothSpatialDimensions() {
        checkConvolution(2);
    }

    @Test
    void preservesStrideAcrossParallelTasksAndBatchOffsets() {
        Tensor images = values(2, 1, 129, 129);
        float[] expected = new float[65 * 65];

        for (int i = 0; i < expected.length; i++) {
            expected[i] = images.get(1, 0, 2 * (i / 65), 2 * (i % 65));
        }

        assertArrayEquals(expected, Tensors.im2col(images, 1, 1, 1, 2).data());
    }

    @Test
    void checksKernelBoundsBeforeStridedExtraction() {
        Tensor image = Tensors.ones(1, 1, 4, 4);

        assertThrows(IllegalArgumentException.class, () -> image.convolve(Tensors.ones(1, 1, 5, 3), 2));
        assertThrows(IllegalArgumentException.class, () -> Tensors.im2col(image, 3, 3, 0));
        assertThrows(IndexOutOfBoundsException.class, () -> Tensors.im2col(image, 1, 3, 3, 1));
    }

    private void checkConvolution(int stride) {
        Tensor input = values(2, 2, 5, 7).withGrad();
        Tensor filter = values(3, 2, 2, 3).withGrad();
        int height = (5 - 2) / stride + 1;
        int width = (7 - 3) / stride + 1;
        Tensor upstream = values(2, 3, height, width);
        float[] output = new float[upstream.elements()];
        float[] dx = new float[input.elements()];
        float[] dw = new float[filter.elements()];

        for (int i = 0; i < output.length; i++) {
            int batch = i / (3 * height * width);
            int kernel = i / (height * width) % 3;
            int y = i / width % height * stride;
            int x = i % width * stride;

            for (int c = 0; c < 2; c++) {
                for (int row = 0; row < 2; row++) {
                    for (int col = 0; col < 3; col++) {
                        int pixel = ((batch * 2 + c) * 5 + y + row) * 7 + x + col;
                        int weight = ((kernel * 2 + c) * 2 + row) * 3 + col;
                        output[i] += input.data()[pixel] * filter.data()[weight];
                        dx[pixel] += upstream.data()[i] * filter.data()[weight];
                        dw[weight] += upstream.data()[i] * input.data()[pixel];
                    }
                }
            }
        }

        Tensor actual = input.convolve(filter, stride);
        actual.backward(upstream);

        assertArrayEquals(upstream.shape().dims(), actual.shape().dims());
        assertArrayEquals(output, actual.data());
        assertArrayEquals(dx, input.grad().data());
        assertArrayEquals(dw, filter.grad().data());
    }

    private Tensor values(int... shape) {
        Tensor tensor = Tensors.zeros(shape);

        for (int i = 0; i < tensor.elements(); i++) {
            tensor.data()[i] = i % 11 - 5;
        }

        return tensor;
    }
}
