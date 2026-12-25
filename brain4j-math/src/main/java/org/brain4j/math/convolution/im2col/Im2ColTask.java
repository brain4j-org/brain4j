package org.brain4j.math.convolution.im2col;

import java.util.concurrent.RecursiveAction;

/**
 * Extracts image patches into row-major form in parallel. Use it through ForkJoin
 * when lowering a convolution to a matrix multiplication.
 */
public class Im2ColTask extends RecursiveAction {

    private static final int PARALLEL_THRESHOLD = 1 << 12;
    private final Im2ColParams params;
    private final int startPatch;
    private final int endPatch;
    private final int stride;

    /**
     * Create a task covering a patch range.
     *
     * @param params shared im2col buffers and geometry
     * @param startPatch first patch index, inclusive
     * @param endPatch last patch index, exclusive
     */
    public Im2ColTask(Im2ColParams params, int startPatch, int endPatch) {
        this(params, startPatch, endPatch, 1);
    }

    /**
     * Extracts patches separated by the given stride along both spatial axes.
     *
     * @param params shared buffers and image dimensions
     * @param startPatch first patch index, inclusive
     * @param endPatch last patch index, exclusive
     * @param stride distance between adjacent patch origins
     */
    public Im2ColTask(Im2ColParams params, int startPatch, int endPatch, int stride) {
        this.stride = stride;
        this.params = params;
        this.startPatch = startPatch;
        this.endPatch = endPatch;
    }

    /**
     * {@inheritDoc}
     */
    @Override
    protected void compute() {
        int patchSize = params.channelCount() * params.filterHeight() * params.filterWidth();
        int work = endPatch - startPatch;

        if (work > PARALLEL_THRESHOLD) {
            int mid = (startPatch + endPatch) >>> 1;
            invokeAll(
                new Im2ColTask(params, startPatch, mid, stride),
                new Im2ColTask(params, mid, endPatch, stride)
            );
            return;
        }

        float[] inputData = params.inputData();
        float[] resultData = params.resultData();
        int inputBase = params.inputBaseOffset();
        int resultBase = params.resultBaseOffset();

        int filterSize = params.filterHeight() * params.filterWidth();
        int inputSize = params.inputHeight() * params.inputWidth();

        for (int patchIndex = startPatch; patchIndex < endPatch; patchIndex++) {
            int inRow = patchIndex / params.outputWidth() * stride;
            int inCol = patchIndex % params.outputWidth() * stride;
            int baseResultOffset = resultBase + patchIndex * patchSize;

            for (int c = 0; c < params.channelCount(); c++) {
                int channelOffsetInput = inputBase + c * inputSize + inCol;
                int channelOffsetResult = c * filterSize + baseResultOffset;

                for (int fh = 0; fh < params.filterHeight(); fh++) {
                    int srcPos = (inRow + fh) * params.inputWidth() + channelOffsetInput;
                    int destPos = channelOffsetResult + fh * params.filterWidth();
                    System.arraycopy(inputData, srcPos, resultData, destPos, params.filterWidth());
                }
            }
        }
    }
}
