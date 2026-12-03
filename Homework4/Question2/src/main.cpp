#include "image_loader.h"
#include "gaussian.h"
#include "gmm.h"
#include "cross_validation.h"
#include "gmm_optimizer.h"
#include "image_segmenter.h"

#include <iostream>
#include <filesystem>
#include <exception>
#include <fstream>
#include <iomanip>
#include <stdexcept>

int main()
{
    try
    {
        std::filesystem::create_directories("data");
        std::filesystem::create_directories("plots");

        std::cout << "=== Original Image ===\n";

        ImageLoader loader("data/302008.jpg");

        loader.printSummary();

        loader.resize(0.5);

        std::cout << "\n=== Resized Image ===\n";

        loader.printSummary();

        loader.saveImage("data/32008_resized.png");

        const FeatureDataset data = 
            loader.extractFeatures();

        std::cout << "\n=== Feature Extraction ===\n";

        std::cout << "Total Feature Vectors: "
                  << data.size() << '\n';

        std::cout << "Feature Dimension: "
                  << FEATURE_DIMENSION << '\n';

        std::cout << "\nFirst Five Feature Vectors:\n";

        for (std::size_t i = 0; i < 5 && i < data.size(); ++i)
        {
            std::cout << "Pixel " << i << ": "
                      << data[i].transpose()
                      << '\n';
        }

        std::cout << "\nFeature extraction completed.\n";

        std::cout << "\n=== Gaussian Distribution Test ===\n";

        GaussianDistribution gaussian;

        const FeatureVector sample1 =
            FeatureVector::Zero();

        const FeatureVector sample2 = 
            FeatureVector::Ones();

        std::cout << "Mean Vector:\n"
                  << gaussian.getMean().transpose()
                  << '\n';

        std::cout << "\nCovariance Matrix:\n"
                  << gaussian.getCovariance()
                  << '\n';

        std::cout << "\nSample 1: "
                  << sample1.transpose() << '\n';

        std::cout << "Probability Density: "
                  << gaussian.probability(sample1)
                  << '\n';

        std::cout << "Log Probability Density: "
                  << gaussian.logProbability(sample1)
                  << '\n';

        std::cout << "\nSample 2: "
                  << sample2.transpose() << '\n';

        std::cout << "Probability Density: "
                  << gaussian.probability(sample2) 
                  << '\n';

        std::cout << "Log Probability Density: "
                  << gaussian.logProbability(sample2)
                  << '\n';

        std::cout << "\n=== Pixel Gaussian Test ===\n";

        FeatureVector pixelMean = 
            FeatureVector::Zero();

        for (const auto& sample : data)
        {
            pixelMean += sample;
        }

        pixelMean /= static_cast<double>(data.size());

        CovarianceMatrix pixelCovariance =
            CovarianceMatrix::Zero();

        for (const auto& sample : data)
        {
            const FeatureVector difference = 
                sample - pixelMean;

            pixelCovariance +=
                difference * difference.transpose();
        }

        pixelCovariance /=
            static_cast<double>(data.size());

        GaussianDistribution pixelGaussian(
            pixelMean,
            pixelCovariance 
        );

        std::cout << "Pixel Mean Vector:\n"
                  << pixelGaussian.getMean().transpose()
                  << '\n';

        std::cout << "\nPixel Covariance Matrix:\n"
                  << pixelGaussian.getCovariance()
                  << '\n';

        std::cout << "\nFirst Five Pixel Log Densities:\n";

        for (std::size_t i = 0; i < 5 && i < data.size(); ++i)
        {
            std::cout << "Pixel " << i << ": "
                      << pixelGaussian.logProbability(data[i])
                      << '\n';
        }

        std::cout << "\n=== GMM Initialization ===\n";

        GMMConfig config;

        config.numComponents = 3;

        config.maxIterations = 100;

        config.tolerance = 1e-4;

        config.seed = 42;

        GaussianMixtureModel gmm(config);

        gmm.initialize(data);

        gmm.printSummary();

        std::cout << "\n=== Initial GMM Evaluation ===\n";

        std::cout << "Total Log-Likelihood: "
                  << gmm.logLikelihood(data)
                  << '\n';

        std::cout << "Average Log-Likelihood: "
                  << gmm.averageLogLikelihood(data)
                  << '\n';

        std::cout << "\n=== First Five Pixel Predictions ===\n";

        for (std::size_t i = 0; i < 5 && i < data.size(); ++i)
        {
            const Eigen::VectorXd posterior = 
                gmm.responsibilities(data[i]);

            std::cout << "\nPixel " << i << ":\n";

            std::cout << "Responsibilities: "
                      << posterior.transpose()
                      << '\n';

            std::cout << "Responsibility Sum: "
                      << posterior.sum()
                      << '\n';

            std::cout << "Predicted Component: "
                      << gmm.predict(data[i])
                      << '\n';
        }

        std::cout <<"\n=== GMM Training ===\n";

        gmm.train(data);

        std::cout << "\n=== Trained GMM Summary ===\n";

        gmm.printSummary();

        std::cout << "\n=== Training Results ===\n";

        std::cout << "Iterations: "
                  << gmm.getIterations()
                  << '\n';

        std::cout << "Converged: "
                  << (gmm.hasConverged() ? "Yes" : "No")
                  << '\n';

        std::cout << "Final Total Log-Likelihood: "
                  << gmm.logLikelihood(data)
                  << '\n';

        std::cout << "Final Average Log-Likelihood: "
                  << gmm.averageLogLikelihood(data)
                  << '\n';

        const auto& history = 
            gmm.getLogLikelihoodHistory();

        std::cout << "Initial Average Log-Likelihood: "
                  << history.front()
                  << '\n';

        std::cout << "Log-Likelihood Improvement: "
                  << history.back() - history.front()
                  << '\n';

        for(std::size_t i = 0; i < 5 && i < data.size(); ++i)
        {
            const Eigen::VectorXd posterior = 
                gmm.responsibilities(data[i]);

            std::cout << "\nPixel " << i << ":\n";

            std::cout << "Responsibilities: "
                      << posterior.transpose()
                      << '\n';
                
            std::cout << "Responsibility Sum: "
                      << posterior.sum()
                      << '\n';

            std::cout << "Predicted Component: "
                      << gmm.predict(data[i])
                      << '\n';
        }

        std::cout << "\n=== Component Pixel Counts ===\n";

        std::vector<std::size_t> componentCounts (
            config.numComponents, 0
        );

        for (const auto& sample : data)
        {
            const int label = gmm.predict(sample);

            componentCounts[label]++;
        }

        std::size_t totalAssigned = 0;

        for (std::size_t k = 0; k < componentCounts.size(); ++k)
        {
            const double percentage = 
                100.0 * componentCounts[k] / 
                static_cast<double>(data.size());

            std::cout << "Component " << k + 1
                      << ": " << componentCounts[k]
                      << " pixels (" << percentage
                      << "%)\n";

            totalAssigned += componentCounts[k];
        }

        std::cout << "Total Assigned Pixels: "
                  << totalAssigned
                  << '\n';

        std::ofstream convergenceFile(
            "data/gmm_convergence.csv"
        );

        if (!convergenceFile)
        {
            throw std::runtime_error(
                "Unable to create convergence file.");
        }

        convergenceFile << "Iteration,AverageLogLikelihood";

        convergenceFile << std::setprecision(10);

        for (std::size_t i = 0; i < history.size(); ++i)
        {
            convergenceFile << i << ","
                            << history[i] << '\n';
        }

        convergenceFile.close();

        std::cout << "\nConvergence history exported.\n";

        std::cout << "\n=== 10-Fold Cross-Validation ===\n";

        CrossValidator validator(10, 42);

        const std::vector<Fold> folds = 
            validator.split(data);

        std::size_t totalTrainingSamples = 0;

        std::size_t totalValidationSamples = 0;

        for (std::size_t i = 0; i < folds.size(); ++i)
        {
            std::cout << "Fold " << i + 1
                      << " | Training: "
                      << folds[i].training.size()
                      << " | Validation: "
                      << folds[i].validation.size()
                      << '\n';

            totalTrainingSamples +=
                folds[i].training.size();

            totalValidationSamples +=
                folds[i].validation.size();
        }

        std::cout << "\nNumber of Folds: "
                  << folds.size() << '\n';

        std::cout << "Total Training Samples Across Folds: "
                  << totalTrainingSamples << '\n';

        std::cout << "Total Validation Samples Across Folds: "
                  << totalValidationSamples << '\n';

        std::cout << "Original Dataset Size: "
                  << data.size() << '\n';

        bool validFolds = true;

        for (const auto& fold : folds)
        {
            if (fold.training.size() + 
                fold.validation.size() != data.size())
            {
                validFolds = false;
            }
        }

        if (totalValidationSamples != data.size() ||
            totalTrainingSamples !=
                data.size() * (folds.size() - 1))
        {
            validFolds = false;
        }

        std::cout << "Cross-Validation Size Check: "
                  << (validFolds ? "PASS" : "FAIL")
                  << '\n';

        std::cout << "\n=== Single-Fold GMM Test ===\n";

        GMMConfig foldConfig;

        foldConfig.numComponents = 3;

        foldConfig.maxIterations = 100;

        foldConfig.tolerance = 1e-4;

        foldConfig.seed = 42;

        GaussianMixtureModel foldGMM(foldConfig);

        foldGMM.train(folds[0].training);

        const double trainingLogLikelihood = 
            foldGMM.averageLogLikelihood(
                folds[0].training);

        const double validationLogLikelihood = 
            foldGMM.averageLogLikelihood(
                folds[0].validation);

        std::cout << "\n=== Fold 1 Results ===\n";

        std::cout << "Number of Components: "
                  << foldConfig.numComponents << '\n';

        std::cout << "Training Samples: "
                  << folds[0].training.size() << '\n';

        std::cout << "Validation Samples: "
                  << folds[0].validation.size() << '\n';

        std::cout << "Average Training Log-Likelihood: "
                  << trainingLogLikelihood << '\n';

        std::cout << "Average Validation Log-Likelihood: "
                  << validationLogLikelihood << '\n';

        std::cout << "Iterations: "
                  << foldGMM.getIterations() << '\n';

        std::cout << "Converged: "
                  << (foldGMM.hasConverged() ? "Yes" : "No")
                  << '\n';

        std::cout << "\n=== GMM Model Order Optimization ===\n";

        const std::vector<std::size_t> componentValues = 
        {
            1, 2, 3, 4, 5,
            6, 7, 8, 9, 10 
        };

        GMMOptimizer optimizer(
            componentValues,
            100,
            1e-4 
        );

        const std::vector<GMMResult> gmmResults = 
            optimizer.gridSearch(folds);

        const GMMResult bestGMM = 
            optimizer.selectBest(gmmResults);

        optimizer.exportResults(
            gmmResults,
            "data/gmm_cv_results.csv"
        );

        std::cout << "\n=== Model Order Comparison ===\n";

        std::cout << std::left 
                  << std::setw(12) << "Components"
                  << std::setw(18) << "Training LL"
                  << std::setw(18) << "Validation LL"
                  << std::setw(18) << "Avg Iterations"
                  << std::setw(12) << "Converged"
                  << '\n';

        std::cout << std::string(18, '-') << '\n';

        std::cout << std::fixed
                  << std::setprecision(6);

        for (const auto& result : gmmResults)
        {
            std::cout 
                << std::setw(12)
                << result.config.numComponents

                << std::setw(18)
                << result.trainingLogLikelihood

                << std::setw(18)
                << result.validationLogLikelihood

                << std::setw(18)
                << result.averageIterations

                << result.convergedFolds
                << "/" << folds.size();

            if (result.config.numComponents == 
                bestGMM.config.numComponents)
            {
                std::cout << " <--- BEST";
            }

            std::cout << '\n';
        }

        std::cout << "\n=== Optimal GMM Configuration ===\n";

        std::cout << "Optimal Number of Components: "
                  << bestGMM.config.numComponents << '\n';

        std::cout << "Average Training Log-Likelihood: "
                  << bestGMM.trainingLogLikelihood << '\n';

        std::cout << "Average Validation Log-Likelihood: "
                  << bestGMM.validationLogLikelihood << '\n';

        std::cout << "Average EM Iterations: "
                  << bestGMM.averageIterations << '\n';

        std::cout << "Converged Folds: "
                  << bestGMM.convergedFolds
                  << "/" << folds.size() << '\n';

        std::cout << "\nCross-Validation results exported.\n";

        std::cout << "\n=== Final GMM Training ===\n";

        GMMConfig finalConfig = bestGMM.config;

        finalConfig.verbose = true;

        GaussianMixtureModel finalGMM(finalConfig);

        finalGMM.train(data);

        std::cout << "\n=== Final GMM Summary ===\n";

        finalGMM.printSummary();

        std::cout << "\n=== Final Training Results ===\n";

        std::cout << "Optimal Number of Components: "
                  << finalConfig.numComponents << '\n';

        std::cout << "Training Samples: "
                  << data.size() << '\n';

        std::cout << "Iterations: "
                  << finalGMM.getIterations() << '\n';

        std::cout << "Converged: "
                  << (finalGMM.hasConverged() ? "Yes" : "No")
                  << '\n';

        std::cout << "Final Total Log-Likelihood: "
                  << finalGMM.logLikelihood(data)
                  << '\n';

        std::cout << "Final Average Log-Likelihood: "
                  << finalGMM.averageLogLikelihood(data)
                  << '\n';

        std::cout << "\n=== Final Pixel Label Assignment ===\n";

        const std::vector<int> finalLabels = 
            ImageSegmenter::assignLabels(
                data,
                finalGMM
            );

        std::cout << "Total Generated Labels: "
                  << finalLabels.size() << '\n';

        std::cout << "\n=== Final Component Pixel Counts ===\n";

        ImageSegmenter::printComponentCounts(
            finalLabels,
            finalConfig.numComponents 
        );

        std::cout << "\n=== Image Segmentation ===\n";

        const cv::Mat segmentedImage = 
            ImageSegmenter::createGrayscaleSegmentation(
                finalLabels,
                loader.getRows(),
                loader.getCols(),
                finalConfig.numComponents 
            );

        ImageSegmenter::saveSegmentation(
            segmentedImage,
            "plots/gmm_segmentation.png"
        );

        std::cout << "Segmented Image Rows: "
                  << segmentedImage.rows << '\n';

        std::cout << "Segmented Image Columns: "
                  << segmentedImage.cols << '\n';

        std::cout << "Segmented Image Channels: "
                  << segmentedImage.channels() << '\n';

        std::cout << "Segmented image save successfully.\n";

        ImageSegmenter::createComparison(
            "data/302008.jpg",
            segmentedImage,
            "plots/gmm_segmentation_comparison.png"
        );

        std::cout << "Side-by-side comparison saved.\n";

        std::ofstream finalConvergenceFile(
            "data/final_gmm_convergence.csv"
        );

        if(!finalConvergenceFile)
        {
            throw std::runtime_error(
                "Unable to export final convergence history.");
        }

        finalConvergenceFile << "Iteration,AverageLogLikelihood\n";

        finalConvergenceFile << std::setprecision(10);

        const auto& finalHistory = 
            finalGMM.getLogLikelihoodHistory();

        for (std::size_t i = 0; i < finalHistory.size(); ++i)
        {
            finalConvergenceFile << i << ","
                                 << finalHistory[i]
                                 << '\n';
        }

        finalConvergenceFile.close();

        std::cout << "Final converge history exported.\n";
    }
    catch (const std::exception& e)
    {
        std::cerr << "Error: "
                  << e.what() << '\n';

        return 1;
    }

    return 0;
}