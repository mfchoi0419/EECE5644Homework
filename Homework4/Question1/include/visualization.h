#pragma once

#include "dataset.h"

#include <string>
#include <functional>

class Visualizer
{
public:
    static void exportDecisionBoundary(
        const std::function<double(const Sample&)>& decision,
        const std::string& filename,
        double minValue = -8.0,
        double maxValue = 8.0,
        double step = 0.1);
    
    static void exportPredictions(
        const Dataset& data,
        const std::function<int(const Sample&)>& predict,
        const std::string& filename);
};