package org.brain4j.transformers.core.architecture;

import java.util.Map;

import com.fasterxml.jackson.databind.JsonNode;
import org.brain4j.core.model.Model;
import org.brain4j.math.gpu.device.Device;
import org.brain4j.math.gpu.device.DeviceUtils;
import org.brain4j.math.tensor.Tensor;
import org.brain4j.math.tensor.impl.CpuTensor;
import org.brain4j.math.tensor.impl.GpuTensor;

/**
 * Maps checkpoint parameters and configuration to an executable model.
 */
public interface ArchitectureAdapter {

    /**
     * Checks the checkpoint model type.
     *
     * @return whether the adapter handles the given model type
     */
    boolean supports(String modelType);

    /**
     * Identifies matrices used directly as the right operand of a linear projection.
     *
     * @return whether the loader can prepare this parameter for inference
     */
    default boolean isProjection(String name) {
        return false;
    }

    /**
     * Prepares a projection as it is decoded, before loading the next weight.
     *
     * @param device target GPU, or {@code null} for CPU
     * @return the parameter with its logical shape and values preserved
     */
    default Tensor prepareWeight(String name, Tensor tensor, Device device) {
        if (!isProjection(name) || tensor.rank() != 2) {
            return tensor;
        }

        if (device != null) {
            return GpuTensor.persistent(tensor, device);
        }

        return tensor instanceof CpuTensor cpu && DeviceUtils.isSimdAvailable() ? cpu.packedCopy() : tensor;
    }

    /**
     * Returns the context limit for incremental inference.
     *
     * @return the maximum number of cached input positions, or zero for full predictions
     */
    default int decodingWindow(JsonNode config) {
        return 0;
    }

    /**
     * Builds the architecture from the checkpoint.
     *
     * @return the compiled model with the supplied parameters
     */
    Model buildModel(JsonNode config, Map<String, Tensor> weights);
}
