#include <iostream>
#include <string>
#include <vector>
#include <onnxruntime_cxx_api.h>


// Turns a shape like {-1, 3, 224, 224} into "[?, 3, 224, 224]".
// -1 means "any size": the batch dimension is flexible (1 image, 8 images, ...).
std::string shape_to_string(const std::vector<std::int64_t>& shape) {
    std::string text = "[";
    for (std::size_t i = 0; i < shape.size(); ++i) {
        if (i > 0) text += ", ";
        text += (shape[i] == -1) ? "?" : std::to_string(shape[i]);
    }
    return text + "]";
}

// ONNX Runtime describes types with an enum (a named number). Make it readable.
std::string type_to_string(ONNXTensorElementDataType type) {
    switch (type) {
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT:   return "float32";
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8:   return "uint8";
        case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64:   return "int64";
        default:                                    return "other (" + std::to_string(type) + ")";
    }
}

int main(int argc, char* argv[]) {
    if (argc < 2) {
        std::cerr << "usage: " << argv[0] << " <model.onnx>\n";
        return 1;
    }
    const char* model_path = argv[1];

    try {
        Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "ml-execution-engine"); // the runtime itself (create once)
        Ort::SessionOptions options;                       // settings (threads etc.), defaults for now
        Ort::Session session(env, model_path, options);    // the loaded model
        Ort::AllocatorWithDefaultOptions allocator;        // memory for the name strings below

        std::cout << "Model: " << model_path << "\n\nInputs:\n";
        for (std::size_t i = 0; i < session.GetInputCount(); ++i) {
            Ort::AllocatedStringPtr name = session.GetInputNameAllocated(i, allocator); // owns the string (RAII)
            Ort::TypeInfo type_info = session.GetInputTypeInfo(i);
            auto tensor_info = type_info.GetTensorTypeAndShapeInfo();
            std::cout << "  " << name.get() << "  " << type_to_string(tensor_info.GetElementType())
                      << "  " << shape_to_string(tensor_info.GetShape()) << "\n";
        }

        std::cout << "\nOutputs:\n";
        for (std::size_t i = 0; i < session.GetOutputCount(); ++i) {
            Ort::AllocatedStringPtr name = session.GetOutputNameAllocated(i, allocator);
            Ort::TypeInfo type_info = session.GetOutputTypeInfo(i);
            auto tensor_info = type_info.GetTensorTypeAndShapeInfo();
            std::cout << "  " << name.get() << "  " << type_to_string(tensor_info.GetElementType())
                      << "  " << shape_to_string(tensor_info.GetShape()) << "\n";
        }
    } catch (const Ort::Exception& e) {
        std::cerr << "ONNX Runtime error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
