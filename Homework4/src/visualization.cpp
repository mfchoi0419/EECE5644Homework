#include "visualization.h"

#include <fstream>
#include <stdexcept>
#include <iomanip>
#include <cmath>

void Visualizer::exportDecisionBoundary(
    const std::function<double(const Sample&)>& decision,
    const std::string& filename,
    double minValue,
    double maxValue,
    double step)
{
    if (step <= 0.0 || maxValue <= minValue)
    {
        throw std::invalid_argument(
            "Invalid decision boundary grid.");
    }

    std::ofstream file(filename);

    if (!file.is_open())
    {
        throw std::runtime_error(
            "Unable to open decision boundary file.");
    }

    file << std::setprecision(10);

    const int intervals = static_cast<int>(
        std::floor((maxValue - minValue) / step + 1e-9)
    );

    for (int i = 0; i <= intervals; ++i)
    {
        const double x1 = minValue + i * step;

        for (int j = 0; j <= intervals; ++j)
        {
            const double x2 = minValue + j * step;

            Sample sample{x1, x2, 0};

            const double score = decision(sample);

            file << x1 << ','
                 << x2 << ','
                 << score << '\n';
        }

        file << '\n';
    }
}

void Visualizer::exportPredictions(
    const Dataset& data,
    const std::function<int(const Sample&)>& predict,
    const std::string& filename)
{
    std::ofstream file(filename);

    if (!file.is_open())
    {
        throw std::runtime_error(
            "Unable to open predictions file.");
    }

    file << "x1,x2,Actual,Predicted,Correct\n";

    file << std::setprecision(10);

    for (const auto& sample : data)
    {
        const int predicted = predict(sample);

        const int correct = 
            predicted == sample.label ? 1 : 0;

        file << sample.x1 << ','
             << sample.x2 << ','
             << sample.label << ','
             << predicted << ','
             << correct << '\n';
    }
}