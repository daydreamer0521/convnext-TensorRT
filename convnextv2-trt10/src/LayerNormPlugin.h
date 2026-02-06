#ifndef LAYER_NORM_PLUGIN_H
#define LAYER_NORM_PLUGIN_H

#include <NvInfer.h>
#include <vector>
#include <string>

using namespace nvinfer1;

// For TensorRT 10 compatibility, use IPluginV3 interface
// But fallback to IPluginV2DynamicExt for TensorRT 8
#if NV_TENSORRT_MAJOR >= 10

class LayerNormPlugin : public IPluginV3,
                        public IPluginV3OneCore,
                        public IPluginV3OneBuild,
                        public IPluginV3OneRuntime {
public:
    LayerNormPlugin(const std::string& name, float epsilon, int hidden_size);
    LayerNormPlugin(const std::string& name, const void* data, size_t length);
    LayerNormPlugin() = delete;
    ~LayerNormPlugin() override = default;

    // IPluginV3 Methods
    IPluginCapability* getCapabilityInterface(PluginCapabilityType type) noexcept override;
    IPluginV3* clone() noexcept override;

    // IPluginV3OneCore Methods
    char const* getPluginName() const noexcept override;
    char const* getPluginVersion() const noexcept override;
    char const* getPluginNamespace() const noexcept override;

    // IPluginV3OneBuild Methods
    int32_t getNbOutputs() const noexcept override;
    int32_t configurePlugin(DynamicPluginTensorDesc const* in, int32_t nbInputs,
                           DynamicPluginTensorDesc const* out, int32_t nbOutputs) noexcept override;
    bool supportsFormatCombination(int32_t pos, DynamicPluginTensorDesc const* inOut,
                                  int32_t nbInputs, int32_t nbOutputs) noexcept override;
    int32_t getOutputDataTypes(DataType* outputTypes, int32_t nbOutputs,
                              DataType const* inputTypes, int32_t nbInputs) const noexcept override;
    int32_t getOutputShapes(DimsExprs const* inputs, int32_t nbInputs, DimsExprs const* shapeInputs,
                           int32_t nbShapeInputs, DimsExprs* outputs, int32_t nbOutputs,
                           IExprBuilder& exprBuilder) noexcept override;

    // IPluginV3OneRuntime Methods
    int32_t onShapeChange(PluginTensorDesc const* in, int32_t nbInputs,
                         PluginTensorDesc const* out, int32_t nbOutputs) noexcept override;
    int32_t enqueue(PluginTensorDesc const* inputDesc, PluginTensorDesc const* outputDesc,
                   void const* const* inputs, void* const* outputs, void* workspace,
                   cudaStream_t stream) noexcept override;
    IPluginV3* attachToContext(IPluginResourceContext* context) noexcept override;
    PluginFieldCollection const* getFieldsToSerialize() noexcept override;
    size_t getWorkspaceSize(DynamicPluginTensorDesc const* inputs, int32_t nbInputs,
                           DynamicPluginTensorDesc const* outputs, int32_t nbOutputs) const noexcept override;

private:
    std::string mName;
    std::string mNamespace;
    float mEpsilon;
    int mHiddenSize;
    PluginFieldCollection mFieldsToSerialize;
    std::vector<PluginField> mDataToSerialize;
};

class LayerNormPluginCreator : public IPluginCreatorV3One {
public:
    LayerNormPluginCreator();
    ~LayerNormPluginCreator() override = default;

    char const* getPluginName() const noexcept override;
    char const* getPluginVersion() const noexcept override;
    char const* getPluginNamespace() const noexcept override;
    IPluginV3* createPlugin(char const* name, PluginFieldCollection const* fc, TensorRTPhase phase) noexcept override;
    PluginFieldCollection const* getFieldNames() noexcept override;
    void setPluginNamespace(char const* pluginNamespace) noexcept override;

private:
    static PluginFieldCollection mFC;
    static std::vector<PluginField> mPluginAttributes;
    std::string mNamespace;
};

#else  // TensorRT 8 compatibility

class LayerNormPlugin : public IPluginV2DynamicExt {
public:
    LayerNormPlugin(const std::string& name, float epsilon, int hidden_size);
    LayerNormPlugin(const std::string& name, const void* data, size_t length);
    LayerNormPlugin() = delete;
    ~LayerNormPlugin() override;

    // IPluginV2DynamicExt Methods
    IPluginV2DynamicExt* clone() const noexcept override;
    int32_t getNbOutputs() const noexcept override;
    DataType getOutputDataType(int32_t index, const DataType* inputTypes, int32_t nbInputs) const noexcept override;
    DimsExprs getOutputDimensions(int32_t outputIndex, const DimsExprs* inputs, int32_t nbInputs, IExprBuilder& exprBuilder) noexcept override;
    bool supportsFormatCombination(int32_t pos, const PluginTensorDesc* inOut, int32_t nbInputs, int32_t nbOutputs) noexcept override;
    void configurePlugin(const DynamicPluginTensorDesc* in, int32_t nbInputs, const DynamicPluginTensorDesc* out, int32_t nbOutputs) noexcept override;
    size_t getWorkspaceSize(const PluginTensorDesc* inputs, int32_t nbInputs, const PluginTensorDesc* outputs, int32_t nbOutputs) const noexcept override;
    int32_t enqueue(const PluginTensorDesc* inputDesc, const PluginTensorDesc* outputDesc, const void* const* inputs, void* const* outputs, void* workspace, cudaStream_t stream) noexcept override;

    // IPluginV2 Methods
    const char* getPluginType() const noexcept override;
    const char* getPluginVersion() const noexcept override;
    void destroy() noexcept override;
    int32_t initialize() noexcept override;
    void terminate() noexcept override;
    size_t getSerializationSize() const noexcept override;
    void serialize(void* buffer) const noexcept override;
    void setPluginNamespace(const char* pluginNamespace) noexcept override;
    const char* getPluginNamespace() const noexcept override;

private:
    std::string mName;
    std::string mNamespace;
    float mEpsilon;
    int mHiddenSize;
};

class LayerNormPluginCreator : public IPluginCreator {
public:
    LayerNormPluginCreator();
    ~LayerNormPluginCreator() override;

    const char* getPluginName() const noexcept override;
    const char* getPluginVersion() const noexcept override;
    const PluginFieldCollection* getFieldNames() noexcept override;
    IPluginV2* createPlugin(const char* name, const PluginFieldCollection* fc) noexcept override;
    IPluginV2* deserializePlugin(const char* name, const void* serialData, size_t serialLength) noexcept override;
    void setPluginNamespace(const char* pluginNamespace) noexcept override;
    const char* getPluginNamespace() const noexcept override;

private:
    static PluginFieldCollection mFC;
    static std::vector<PluginField> mPluginAttributes;
    std::string mNamespace;
};

#endif // NV_TENSORRT_MAJOR >= 10

#endif // LAYER_NORM_PLUGIN_H
