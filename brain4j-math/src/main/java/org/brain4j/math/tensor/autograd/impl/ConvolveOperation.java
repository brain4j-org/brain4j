package org.brain4j.math.tensor.autograd.impl;

import java.util.Arrays;

import org.silicon.api.kernel.ComputeSize;

import org.brain4j.math.Tensors;
import org.brain4j.math.gpu.GpuContext;
import org.brain4j.math.gpu.device.Device;
import org.brain4j.math.gpu.kernel.KernelFactory;
import org.brain4j.math.tensor.Tensor;
import org.brain4j.math.tensor.autograd.Operation;
import org.brain4j.math.tensor.impl.CpuTensor;
import org.brain4j.math.tensor.impl.GpuTensor;

/**
 * Runs 2D convolution with autograd. Use it to record strided filtering in the
 * computation graph.
 *
 * @param stride step between filter positions
 */
public record ConvolveOperation(int stride) implements Operation {

    /**
     * Create a unit-stride convolution.
     */
    public ConvolveOperation() {
        this(1);
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public Tensor compute(Tensor... inputs) {
        return operand(inputs[0]).convolve(operand(inputs[1]), stride);
    }

    private static Tensor operand(Tensor input) {
        return input instanceof CpuTensor cpu ? cpu.detach() : input.copy();
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public Tensor[] backward(Tensor gradOutput, Tensor output, Tensor... inputs) {
        Tensor input = inputs[0];
        Tensor filter = inputs[1];

        Device device = resolveDevice(input, filter, gradOutput);

        if (device == null) {
            return backwardCpu(gradOutput, operand(input), operand(filter));
        }

        return backwardGpu(
            input.to(device),
            filter.to(device),
            gradOutput.to(device),
            device
        );
    }

    private Tensor[] backwardGpu(Tensor input, Tensor filter, Tensor gradOutput, Device device) {
        if (!(input instanceof GpuTensor gpuInput)
            || !(filter instanceof GpuTensor gpuFilter)
            || !(gradOutput instanceof GpuTensor gpuGradOutput)) {
            throw new IllegalStateException("GPU backward expected GPU tensors");
        }

        int[] inputShape = gpuInput.shape().dims();
        int[] filterShape = gpuFilter.shape().dims();
        int[] gradOutputShape = gpuGradOutput.shape().dims();

        if (inputShape.length != 4 || filterShape.length != 4 || gradOutputShape.length != 4) {
            throw new IllegalArgumentException("2D convolution backward requires 4D tensors");
        }

        int batch = inputShape[0];
        int inChannels = inputShape[1];
        int inHeight = inputShape[2];
        int inWidth = inputShape[3];

        int numFilters = filterShape[0];
        int kernelHeight = filterShape[2];
        int kernelWidth = filterShape[3];

        int outHeight = gradOutputShape[2];
        int outWidth = gradOutputShape[3];

        GpuTensor gradInput = new GpuTensor(device, inputShape);
        GpuTensor gradFilter = new GpuTensor(device, filterShape);

        int tile = 8;
        ComputeSize local = new ComputeSize(tile, tile, 1);

        ComputeSize gradInputGlobal = new ComputeSize(
            roundUp(inWidth, tile),
            roundUp(inHeight * inChannels, tile),
            Math.max(1, batch)
        );

        ComputeSize gradFilterGlobal = new ComputeSize(
            roundUp(kernelWidth, tile),
            roundUp(kernelHeight * inChannels, tile),
            Math.max(1, numFilters)
        );

        try (GpuContext.QueueHandle qh = GpuContext.getOrCreateQueue(device)) {
            KernelFactory.create(device, "conv2d_backward_input_nchw")
                .buffer(gpuGradOutput.dataBuffer())
                .buffer(gpuFilter.dataBuffer())
                .buffer(gradInput.dataBuffer())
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
                .launch(qh.queue(), gradInputGlobal, local);

            KernelFactory.create(device, "conv2d_backward_filter_nchw")
                .buffer(gpuInput.dataBuffer())
                .buffer(gpuGradOutput.dataBuffer())
                .buffer(gradFilter.dataBuffer())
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
                .launch(qh.queue(), gradFilterGlobal, local);
        }

        return new Tensor[] { gradInput, gradFilter };
    }

    private Tensor[] backwardCpu(Tensor gradOutput, Tensor input, Tensor filter) {
        int[] inputShape = input.shape().dims();
        int[] filterShape = filter.shape().dims();

        int batch = inputShape[0];
        int inChannels = inputShape[1];
        int inHeight = inputShape[2];
        int inWidth = inputShape[3];

        int numFilters = filterShape[0];
        int filterHeight = filterShape[2];
        int filterWidth = filterShape[3];

        int outHeight = gradOutput.shape().dims()[2];
        int outWidth = gradOutput.shape().dims()[3];

        Tensor gradInput = Tensors.zerosLike(input);
        Tensor gradFilter = Tensors.zerosLike(filter);

        int batchSize = inChannels * inHeight * inWidth;
        float[] gradInputData = gradInput.data();
        float[] upstream = gradOutput.data();
        int outputSize = numFilters * outHeight * outWidth;
        Tensor filterRows = filter.reshape(numFilters, inChannels * filterHeight * filterWidth);

        for (int b = 0; b < batch; b++) {
            Tensor xCol = Tensors.im2col(input, b, filterHeight, filterWidth, stride);
            float[] gradient = Arrays.copyOfRange(upstream, b * outputSize, (b + 1) * outputSize);
            Tensor dYCol = Tensors.create(new int[] {numFilters, outHeight * outWidth}, gradient);
            Tensor dWCol = dYCol.matmul(xCol.transpose());
            gradFilter.addHere(dWCol.reshape(filterShape));

            // Compute one contiguous row per patch so col2im can consume the lazy transpose directly.
            Tensor dXCol = dYCol.transpose().matmul(filterRows).transpose();
            Tensor dInputBatch = Tensors.col2im(
                dXCol, inChannels, inHeight, inWidth, filterHeight, filterWidth, stride
            );

            float[] dInputData = dInputBatch.data();
            System.arraycopy(dInputData, 0, gradInputData, b * batchSize, batchSize);
        }

        return new Tensor[] { gradInput, gradFilter };
    }

    private Device resolveDevice(Tensor... tensors) {
        for (Tensor tensor : tensors) {
            if (tensor instanceof GpuTensor gpu) {
                return gpu.device();
            }

        }

        return null;
    }

    private int roundUp(int value, int tile) {
        int remainder = value % tile;
        return remainder == 0 ? value : value + tile - remainder;
    }
}
