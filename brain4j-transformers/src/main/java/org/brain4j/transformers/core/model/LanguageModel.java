package org.brain4j.transformers.core.model;

import java.io.FileNotFoundException;
import java.io.IOException;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Optional;
import java.util.function.Consumer;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import org.brain4j.core.importing.SafeTensors;
import org.brain4j.core.model.Model;
import org.brain4j.math.Tensors;
import org.brain4j.math.data.StatesCache;
import org.brain4j.math.gpu.device.Device;
import org.brain4j.math.tensor.Tensor;
import org.brain4j.transformers.api.ModelFile;
import org.brain4j.transformers.api.ModelInfo;
import org.brain4j.transformers.core.architecture.ArchitectureAdapter;
import org.brain4j.transformers.core.architecture.ArchitectureRegistry;
import org.brain4j.transformers.tokenizers.impl.BytePairTokenizer;
import org.brain4j.transformers.tokenizers.model.Tokenizer;

/**
 * Loads a language model and generates text with its tokenizer.
 */
public class LanguageModel implements InferenceProvider {
    
    public static final ObjectMapper MAPPER = new ObjectMapper();
    
    private final String id;
    private final ModelInfo info;
    private final List<ModelFile> files;
    private final Map<String, Object> config;
    
    // Inference
    private Model model;
    private Tokenizer tokenizer;
    private int decodingWindow;
    
    public LanguageModel(String id, ModelInfo info, List<ModelFile> files, Map<String, Object> config) {
        this.id = id;
        this.info = info;
        this.files = files;
        this.config = config;
    }
    
    /**
     * Loads the checkpoint for CPU inference.
     *
     * @return this model
     * @throws IOException if a model file cannot be read
     */
    public LanguageModel compile() throws IOException {
        return compile(null);
    }

    /**
     * Loads projection weights directly onto the target device.
     *
     * @param device initialized GPU, or {@code null} for CPU
     * @return this model
     * @throws IOException if a model file cannot be read
     */
    public LanguageModel compile(Device device) throws IOException {
        this.tokenizer = new BytePairTokenizer();
        
        ModelFile configFile = findOrThrow("config.json", "config.json was not found!");
        ModelFile weightsFile = findOrThrow("model.safetensors", "model.safetensors was not found!");
        ModelFile tokenizerFile = findOrThrow("tokenizer.json", "tokenizer.json was not found!");
        
        JsonNode config = MAPPER.readTree(configFile.path().toFile());
        String modelType = config.get("model_type").asText();
        
        tokenizer.load(tokenizerFile.path().toFile());
        tokenizer.setBosTokenId(config.get("bos_token_id").asInt());
        tokenizer.setEosTokenId(config.get("eos_token_id").asInt());
        
        ArchitectureAdapter adapter = ArchitectureRegistry.findAdapter(modelType);
        Map<String, Tensor> weights = SafeTensors.load(weightsFile.path(),
            (name, tensor) -> adapter.prepareWeight(name, tensor, device));
        this.model = adapter.buildModel(config, weights);
        this.decodingWindow = adapter.decodingWindow(config);

        return device == null ? this : to(device);
    }
    
    /**
     * {@inheritDoc}
     */
    @Override
    public String chat(String prompt) {
        return chat(prompt, SamplingConfig.defaultConfig());
    }
    
    /**
     * {@inheritDoc}
     */
    @Override
    public String chat(String prompt, SamplingConfig config) {
        return chat(prompt, config, x -> {});
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public String chat(String prompt, SamplingConfig config, Consumer<String> tokenConsumer) {
        List<String> tokens = tokenizer.splitTokens(prompt);
        Tensor input = tokenizer.encode(tokens);

        if (tokenizer.bosTokenId() != tokenizer.eosTokenId()) {
            input = input.concat(Tensors.scalar(tokenizer.bosTokenId()));
        }

        long positions = (long) input.elements() + config.maxLength() - 1;

        try (StatesCache cache = positions > 0 && positions <= decodingWindow
            ? StatesCache.forDecoding((int) positions)
            : new StatesCache()) {
            return generate(prompt, input, config, tokenConsumer, cache);
        }
    }

    private String generate(String prompt, Tensor input, SamplingConfig config,
                            Consumer<String> tokenConsumer, StatesCache cache) {
        StringBuilder response = new StringBuilder(prompt);

        for (int step = 0; step < config.maxLength(); step++) {
            Tensor batch = input.unsqueeze(0);
            Tensor logits = model.predict(cache, batch)[0].cpu().squeeze();
            int nextToken = selectToken(logits, config);
            String token = tokenizer.decode(nextToken);
            tokenConsumer.accept(token);

            if (nextToken == tokenizer.eosTokenId()) {
                break;
            }

            response.append(token);

            if (cache.isDecoding()) {
                cache.advance(input.elements());
                input = Tensors.scalar(nextToken);
            } else {
                input = input.concat(Tensors.scalar(nextToken));
            }
        }

        return response.toString();
    }

    static int selectToken(Tensor logits, SamplingConfig config) {
        if (config.temperature() == 0.0) {
            return logits.argmax();
        }

        Tensor distribution = logits.softmax(config.temperature());
        int[] topTokens = Tensors.topK(config.topK(), distribution.data());

        return topTokens[config.random().nextInt(topTokens.length)];
    }

    /**
     * Moves the compiled model to the target device.
     *
     * @param device target GPU, or null for CPU
     * @return this model
     */
    public LanguageModel to(Device device) {
        Objects.requireNonNull(model, "Model has not been compiled!");
        model = model.to(device);
        return this;
    }

    /**
     * {@inheritDoc}
     */
    @Override
    public LanguageModel fork(Device device) {
        Objects.requireNonNull(model, "Model has not been compiled!");
        Objects.requireNonNull(device, "Device cannot be null!");

        LanguageModel languageModel = new LanguageModel(id, info, files, config);
        languageModel.model = model.fork(device);
        languageModel.tokenizer = tokenizer;
        languageModel.decodingWindow = decodingWindow;
        return languageModel;
    }

    public Optional<ModelFile> find(String filename) {
        return files.stream().filter(file -> file.name().equals(filename)).findFirst();
    }
    
    private ModelFile findOrThrow(String filename, String message) throws FileNotFoundException {
        return find(filename).orElseThrow(() -> new FileNotFoundException(message));
    }
    
    public List<ModelFile> filesByFormat(String format) {
        return files.stream().filter(file -> file.format().equalsIgnoreCase(format)).toList();
    }
    
    public long totalSize() {
        return files.stream().mapToLong(ModelFile::size).sum();
    }
    
    public String id() {
        return id;
    }
    
    public ModelInfo info() {
        return info;
    }
    
    public List<ModelFile> files() {
        return files;
    }
    
    public Map<String, Object> config() {
        return config;
    }
    
    public Model model() {
        return model;
    }
    
    public Tokenizer tokenizer() {
        return tokenizer;
    }
}
