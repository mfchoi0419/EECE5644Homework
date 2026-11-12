#include <iostream>
#include <vector>
#include <random>
#include <array>
#include <cmath>
#include <algorithm>
#include <numeric>
#include <fstream>
using namespace std;

// 3-dimensional observation
struct Point3D
{
    double x1;
    double x2;
    double x3;
    int label;
};

// Parameters of 3D Gaussian distribution
struct GaussianClass
{
    array<double, 3> mean;
    array<array<double, 3>, 3> covariance;
};

class GaussianDataGenerator
{
private:
    vector<GaussianClass> classes;
    mt19937 rng;

public:
    GaussianDataGenerator(unsigned int seed = 42)
        : rng(seed)
    {
        double a = 1.0;

        array<array<double, 3>, 3> covariance = {{
            {{1.0, 0.0, 0.0}},
            {{0.0, 1.0, 0.0}},
            {{0.0, 0.0, 1.0}}
        }};

        classes = {
            {{-a, -a, -a}, covariance},
            {{-a,  a,  a}, covariance},
            {{ a, -a,  a}, covariance},
            {{ a,  a, -a}, covariance}
        };
    }

    vector<Point3D> generateDataset(int N)
    {
        vector<Point3D> data;
        data.reserve(N);

        uniform_int_distribution<int> classDistribution(0, 3);
        normal_distribution<double> normal(0.0, 1.0);

        for (int i = 0; i < N; i++)
        {
            int label = classDistribution(rng);
            const GaussianClass& gaussian = classes[label];

            Point3D point;

            point.x1 = gaussian.mean[0] + normal(rng);
            point.x2 = gaussian.mean[1] + normal(rng);
            point.x3 = gaussian.mean[2] + normal(rng);
            point.label = label;

            data.push_back(point);
        }

        return data;
    }
};

class MAPClassifier
{
private:
    vector<array<double, 3>> means;

public:
    MAPClassifier()
    {
        double a = 1.0;

        means = {
            {-a, -a, -a},
            {-a,  a,  a},
            { a, -a,  a},
            { a,  a, -a}
        };
    }

    int predict(const Point3D& point) const
    {
        int bestClass = 0;
        double minimumDistance = 1e300;

        for (int k = 0; k < 4; k++)
        {
            double dx1 = point.x1 - means[k][0];
            double dx2 = point.x2 - means[k][1];
            double dx3 = point.x3 - means[k][2];

            double distanceSquared = 
                dx1 * dx1 + 
                dx2 * dx2 +
                dx3 * dx3;

            if (distanceSquared < minimumDistance)
            {
                minimumDistance = distanceSquared;
                bestClass = k;
            }
        }

        return bestClass;
    }

    double calculateError(const vector<Point3D>& data)
    {
        int errors = 0;

        for (const Point3D& point : data)
        {
            int predictedClass = predict(point);

            if (predictedClass != point.label)
            {
                errors++;
            }
        }

        return static_cast<double>(errors) / data.size();
    }
};

class MLP
{
private:
    int inputSize;
    int hiddenSize;
    int outputSize;

    vector<vector<double>> W1;
    vector<vector<double>> W2;

    vector<double> b1;
    vector<double> b2;

    mt19937 rng;

    // Exponential Linear Unit activation
    double ELU(double x) const
    {
        if (x > 0.0)
        {
            return x;
        }

        return exp(x) - 1.0;
    }

    // ELU derivative, used later for backpropogation
    double ELUDerivative(double x) const
    {
        if (x > 0.0)
        {
            return 1.0;
        }

        return exp(x);
    }

public:
    MLP(int P, unsigned int seed = 42)
        : inputSize(3),
          hiddenSize(P),
          outputSize(4),
          rng(seed)
    {
        W1.resize(hiddenSize, vector<double>(inputSize));
        W2.resize(outputSize, vector<double>(hiddenSize));

        b1.resize(hiddenSize, 0.0);
        b2.resize(outputSize, 0.0);

        // Initialize weights using scaled random values
        normal_distribution<double> normal(0.0, 1.0);

        double scale1 = sqrt(2.0 / inputSize);
        double scale2 = sqrt(2.0 / hiddenSize);

        for (int j = 0; j < hiddenSize; j++)
        {
            for (int i = 0; i < inputSize; i++)
            {
                W1[j][i] = normal(rng) * scale1;
            }
        }

        for (int k = 0; k < outputSize; k++)
        {
            for (int j = 0; j < hiddenSize; j++)
            {
                W2[k][j] = normal(rng) * scale2;
            }
        }
    }

    vector<double> predictProbability(const Point3D& point) const
    {
        double input[3] = {
            point.x1,
            point.x2,
            point.x3
        };

        vector<double> hidden(hiddenSize);

        // First layer: weighted sum followed by ELU
        for (int j = 0; j < hiddenSize; j++)
        {
            double z = b1[j];

            for (int i = 0; i < inputSize; i++)
            {
                z += W1[j][i] * input[i];
            }

            hidden[j] = ELU(z);
        }

        // Second layer: output logits
        vector<double> logits(outputSize);

        for (int k = 0; k < outputSize; k++)
        {
            double z = b2[k];

            for (int j = 0; j < hiddenSize; j++)
            {
                z += W2[k][j] * hidden[j];
            }

            logits[k] = z;
        }

        // Numerically stable softmax
        double maxLogit = *max_element(
            logits.begin(), logits.end()
        );

        vector<double> probabilities(outputSize);
        double sumExp = 0.0;

        for (int k = 0; k < outputSize; k++)
        {
            probabilities[k] = exp(logits[k] - maxLogit);
            sumExp += probabilities[k];
        }

        for (int k = 0; k < outputSize; k++)
        {
            probabilities[k] /= sumExp;
        }

        return probabilities;
    }

    void train(const vector<Point3D>& data,
               int epochs = 100,
               double learningRate = 0.01,
               int batchSize = 32)
    {
        vector<int> indices(data.size());
        iota(indices.begin(), indices.end(), 0);

        for (int epoch = 0; epoch < epochs; epoch++)
        {
            shuffle(indices.begin(), indices.end(), rng);

            for (int start = 0; start < static_cast<int>(data.size());
                 start += batchSize)
            {
                int end = min(start + batchSize,
                              static_cast<int>(data.size()));

                int currentBatchSize = end - start;

                vector<vector<double>> dW1(
                    hiddenSize, vector<double>(inputSize, 0.0));

                vector<vector<double>> dW2(
                    outputSize, vector<double>(hiddenSize, 0.0));
                
                vector<double> db1(hiddenSize, 0.0);
                vector<double> db2(outputSize, 0.0);

                for (int n = start; n < end; n++)
                {
                    const Point3D& point = data[indices[n]];

                    double input[3] = {
                        point.x1, point.x2, point.x3
                    };

                    // Forward pass: hidden layer
                    vector<double> hiddenZ(hiddenSize);
                    vector<double> hiddenA(hiddenSize);

                    for (int j = 0; j < hiddenSize; j++)
                    {
                        double z = b1[j];

                        for (int i = 0; i < inputSize; i++)
                        {
                            z+= W1[j][i] * input[i];
                        }

                        hiddenZ[j] = z;
                        hiddenA[j] = ELU(z);
                    }

                    // Forward pass: output layer
                    vector<double> logits(outputSize);

                    for (int k = 0; k < outputSize; k++)
                    {
                        double z = b2[k];

                        for (int j = 0; j < hiddenSize; j++)
                        {
                            z += W2[k][j] * hiddenA[j];
                        }

                        logits[k] = z;
                    }

                    // Stable softmax
                    double maxLogit = *max_element(
                        logits.begin(), logits.end());
                    
                    vector<double> probabilities(outputSize);
                    double sumExp = 0.0;

                    for (int k = 0; k < outputSize; k++)
                    {
                        probabilities[k] = exp(logits[k] - maxLogit);
                        sumExp += probabilities[k];
                    }

                    for (int k = 0; k < outputSize; k++)
                    {
                        probabilities[k] /= sumExp;
                    }

                    // Output-layer gradients
                    vector<double> delta2(outputSize);

                    for (int k = 0; k < outputSize; k++)
                    {
                        double target = (point.label == k) ? 1.0 : 0.0;

                        delta2[k] = probabilities[k] - target;

                        db2[k] += delta2[k];

                        for (int j = 0; j < hiddenSize; j++)
                        {
                            dW2[k][j] += delta2[k] * hiddenA[j];
                        }
                    }

                    // Hidden-layer gradients
                    for (int j = 0; j < hiddenSize; j++)
                    {
                        double gradient = 0.0;

                        for (int k = 0; k < outputSize; k++)
                        {
                            gradient += W2[k][j] * delta2[k];
                        }

                        double delta1 = 
                            gradient * ELUDerivative(hiddenZ[j]);

                        db1[j] += delta1;

                        for (int i = 0; i < inputSize; i++)
                        {
                            dW1[j][i] += delta1 * input[i];
                        }
                    }
                }

                // Update weights and biases
                double scale = learningRate / currentBatchSize;

                for (int j = 0; j < hiddenSize; j++)
                {
                    b1[j] -= scale * db1[j];

                    for (int i = 0; i < inputSize; i++)
                    {
                        W1[j][i] -= scale * dW1[j][i];
                    }
                }

                for (int k = 0; k < outputSize; k++)
                {
                    b2[k] -= scale * db2[k];

                    for (int j = 0; j < hiddenSize; j++)
                    {
                        W2[k][j] -= scale * dW2[k][j];
                    }
                }
            }
        }
    }

    double calculateError(const vector<Point3D>& data) const
    {
        int errors = 0;

        for (const Point3D& point : data)
        {
            vector<double> probabilities = predictProbability(point);

            int predictedClass = static_cast<int>(
                max_element(probabilities.begin(),
                            probabilities.end()) - probabilities.begin());
            
            if (predictedClass != point.label)
            {
                errors++;
            }
        }

        return static_cast<double>(errors) / data.size();
    }

    double calculateCrossEntropy(const vector<Point3D>& data) const
    {
        double totalLoss = 0.0;

        for (const Point3D& point : data)
        {
            vector<double> probabilities = predictProbability(point);

            double probability = max(
                probabilities[point.label], 1e-15);
                
            totalLoss -= log(probability);
        }

        return totalLoss / data.size();
    }
};
  
class MLPCrossValidator
{
private:
    int numFolds;
    int numRestarts;
    int epochs;
    double learningRate;
    int batchSize;

    vector<int> candidateP;

public:
    MLPCrossValidator()
    {
        numFolds = 10;
        numRestarts = 3;
        epochs = 100;
        learningRate = 0.01;
        batchSize = 32;

        candidateP = {2, 5, 10, 20, 40};
    }

    int selectBestP(const vector<Point3D>& data, unsigned int seed = 42)
    {
        mt19937 rng(seed);

        // Shuffle sample indices
        vector<int> indices(data.size());

        iota(indices.begin(), indices.end(), 0);
        shuffle(indices.begin(), indices.end(), rng);

        // Create approximately equal-sized folds
        vector<vector<int>> folds(numFolds);

        for (int i = 0; i < static_cast<int>(indices.size()); i++)
        {
            folds[i % numFolds].push_back(indices[i]);
        }

        double bestCVError = 1e300;
        int bestP = candidateP[0];

        cout << "\n========== 10-FOLD CROSS-VALIDATION ==========\n";
        cout << "Dataset Size: " << data.size() << endl;

        for (int P : candidateP)
        {
            double totalErrors = 0.0;
            int totalValidationSamples = 0;

            for (int fold = 0; fold < numFolds; fold++)
            {
                vector<Point3D> trainData;
                vector<Point3D> validationData;

                for (int f = 0; f < numFolds; f++)
                {
                    for (int index : folds[f])
                    {
                        if (f == fold)
                        {
                            validationData.push_back(data[index]);
                        }
                        else
                        {
                            trainData.push_back(data[index]);
                        }
                    }
                }

                double bestTrainingLoss = 1e300;
                double selectedValidationError = 1.0;

                // Multiple random initializations
                for (int restart = 0; restart < numRestarts; restart++)
                {
                    unsigned int modelSeed = 
                        static_cast<unsigned int>(rng());

                    MLP model(P, modelSeed);

                    model.train(trainData, 
                                epochs, 
                                learningRate, 
                                batchSize);
                        
                    double trainingLoss = 
                        model.calculateCrossEntropy(trainData);

                    // Select restart by training likelihood,
                    // not by validation performance
                    if (isfinite(trainingLoss) && trainingLoss < bestTrainingLoss)
                    {
                        bestTrainingLoss = trainingLoss;

                        selectedValidationError = 
                            model.calculateError(validationData);
                    }
                }

                totalErrors += selectedValidationError * 
                               validationData.size();

                totalValidationSamples +=
                    static_cast<int>(validationData.size());
            }

            double averageError = 
                totalErrors / totalValidationSamples;

            cout << "P = " << P
                 << " | CV Error = "
                 << averageError * 100.0 << "%" << endl;

            if (averageError < bestCVError)
            {
                bestCVError = averageError;
                bestP = P;
            }
        }

        cout << "\nSelected Hidden Neurons: "
             << bestP << endl;

        cout << "Minimum CV Error: "
             << bestCVError * 100.0 << "%" << endl; 

        return bestP;
    }
};

class FinalMLPTrainer
{
private:
    int numRestarts;
    int epochs;
    double learningRate;
    int batchSize;

public:
    FinalMLPTrainer()
    {
        numRestarts = 5;
        epochs = 100;
        learningRate = 0.01;
        batchSize = 32;
    }

    MLP trainBestModel(const vector<Point3D>& trainData,
                       int P,
                       unsigned int seed = 42)
    {
        mt19937 rng(seed);

        double bestLoss = 1e300;
        MLP bestModel(P, seed);

        cout << "\nTraining Final MLP" << endl;
        cout << "Training Samples: " << trainData.size() << endl;
        cout << "Selected Hidden Neurons: " << P << endl;

        for (int restart = 0; restart < numRestarts; restart++)
        {
            unsigned int modelSeed = 
                static_cast<unsigned int>(rng());

            MLP model(P, modelSeed);

            model.train(trainData,
                        epochs,
                        learningRate,
                        batchSize);

            double trainingLoss = 
                model.calculateCrossEntropy(trainData);

            cout << "Restart " << restart + 1
                 << " | Training Cross-Entropy = "
                 << trainingLoss << endl;

            // Minimum cross-entropy corresponds to
            // maximum average training log-likelihood
            if (isfinite(trainingLoss) && trainingLoss < bestLoss)
            {
                bestLoss = trainingLoss;
                bestModel = model;
            }
        }

        cout << "Best Training Cross Entropy: "
             << bestLoss << endl;

        return bestModel;
    }
};

class ResultsExporter
{
public:
    void saveTestErrors(
        const string& filename,
        const vector<int>& trainingSizes,
        const vector<int>& selectedP,
        const vector<double>& mlpErrors,
        double mapError)
    {
        ofstream file(filename);

        if (!file.is_open())
        {
            cerr << "Error: Could not open " << filename << endl;
            return;
        }

        file << "N,P,MLP_Error,MAP_Error\n";

        for (int i = 0; i < static_cast<int>(trainingSizes.size()); i++)
        {
            file << trainingSizes[i] << ","
                 << selectedP[i] << ","
                 << mlpErrors[i] * 100.0 << ","
                 << mapError * 100.0<< "\n";
        }

        file.close();

        cout << "\nResults saved to " << filename << endl;
    }
};

int main()
{
    // =====================================================
    // STEP 1: DATA GENERATION
    // =====================================================

    GaussianDataGenerator generator(42);

    vector<Point3D> D100 = generator.generateDataset(100);
    vector<Point3D> D500 = generator.generateDataset(500);
    vector<Point3D> D1000 = generator.generateDataset(1000);
    vector<Point3D> D5000 = generator.generateDataset(5000);
    vector<Point3D> D10000 = generator.generateDataset(10000);
    vector<Point3D> Dtest = generator.generateDataset(100000);

    cout << "========== QUESTION 1: DATA GENERATION ==========\n";

    cout << "D100: " << D100.size() << endl;
    cout << "D500: " << D500.size() << endl;
    cout << "D1000: " << D1000.size() << endl;
    cout << "D5000: " << D5000.size() << endl;
    cout << "D10000: " << D10000.size() << endl;
    cout << "Dtest: " << Dtest.size() << endl;

    cout << "\nFirst 5 Samples from D100:\n";

    for (int i = 0; i < 5; i++)
    {
        cout << D100[i].x1 << ", "
             << D100[i].x2 << ", "
             << D100[i].x3 << " | Class "
             << D100[i].label << endl;
    }


    // =====================================================
    // STEP 2: THEORETICALLY OPTIMAL MAP CLASSIFIER
    // =====================================================

    cout << "\n========== THEORETICALLY OPTIMAL MAP CLASSIFIER ==========\n";

    MAPClassifier classifier;

    double mapError = classifier.calculateError(Dtest);

    cout << "Test Samples: " << Dtest.size() << endl;
    cout << "Classification Error: " << mapError << endl;
    cout << "Classification Error (%): "
         << mapError * 100.0 << "%" << endl;

    if (mapError >= 0.10 && mapError <= 0.20)
    {
        cout << "MAP Error Requirement: Satisfied" << endl;
    }
    else
    {
        cout << "MAP Error Requirement: Not Satisfied" << endl;
    }

    // =====================================================
    // STEP 6: 10-FOLD CROSS-VALIDATION
    // =====================================================

    cout << "\n========== MODEL ORDER SELECTION ==========\n";

    MLPCrossValidator crossValidator;

    int bestP100 = crossValidator.selectBestP(D100, 42);
    int bestP500 = crossValidator.selectBestP(D500, 42);
    int bestP1000 = crossValidator.selectBestP(D1000, 42);
    int bestP5000 = crossValidator.selectBestP(D5000, 42);
    int bestP10000 = crossValidator.selectBestP(D10000, 42);


    // =====================================================
    // STEP 7: CROSS-VALIDATION SUMMARY
    // =====================================================

    cout << "\n========== CROSS-VALIDATION SUMMARY ==========\n";

    cout << "N = 100   | Best P = " << bestP100 << endl;
    cout << "N = 500   | Best P = " << bestP500 << endl;
    cout << "N = 1000  | Best P = " << bestP1000 << endl;
    cout << "N = 5000  | Best P = " << bestP5000 << endl;
    cout << "N = 10000 | Best P = " << bestP10000 << endl;

    cout << "\n========== QUESTION 1: CROSS-VALIDATION COMPLETE ==========\n";

    // =====================================================
    // STEP 8: FINAL MLP TRAINING
    // =====================================================

    cout << "\n========== FINAL MLP TRAINING ==========\n";

    FinalMLPTrainer finalTrainer;

    MLP finalModel100 = finalTrainer.trainBestModel(
        D100, bestP100, 42);

    MLP finalModel500 = finalTrainer.trainBestModel(
        D500, bestP500, 43);

    MLP finalModel1000 = finalTrainer.trainBestModel(
        D1000, bestP1000, 44);

    MLP finalModel5000 = finalTrainer.trainBestModel(
        D5000, bestP5000, 45);

    MLP finalModel10000 = finalTrainer.trainBestModel(
        D10000, bestP10000, 46);


    // =====================================================
    // STEP 9: FINAL TEST ERROR EVALUATION
    // =====================================================

    cout << "\n========== FINAL TEST ERROR RESULTS ==========\n";

    double error100 = finalModel100.calculateError(Dtest);
    double error500 = finalModel500.calculateError(Dtest);
    double error1000 = finalModel1000.calculateError(Dtest);
    double error5000 = finalModel5000.calculateError(Dtest);
    double error10000 = finalModel10000.calculateError(Dtest);

    cout << "N = 100   | P = " << bestP100
         << " | Test Error = " << error100 * 100.0 << "%" << endl;

    cout << "N = 500   | P = " << bestP500
         << " | Test Error = " << error500 * 100.0 << "%" << endl;

    cout << "N = 1000  | P = " << bestP1000
         << " | Test Error = " << error1000 * 100.0 << "%" << endl;

    cout << "N = 5000  | P = " << bestP5000
         << " | Test Error = " << error5000 * 100.0 << "%" << endl;

    cout << "N = 10000 | P = " << bestP10000
         << " | Test Error = " << error10000 * 100.0 << "%" << endl;

    cout << "\nTheoretical MAP Test Error: "
         << mapError * 100.0 << "%" << endl;

    cout << "\n========== QUESTION 1 COMPLETE ==========\n";


    // =====================================================
    // STEP 10: EXPORT FINAL RESULTS TO CSV
    // =====================================================

    cout << "\n========== EXPORT RESULTS ==========\n";

    vector<int> trainingSizes = {
        100, 500, 1000, 5000, 10000
    };

    vector<int> selectedP = {
        bestP100,
        bestP500,
        bestP1000,
        bestP5000,
        bestP10000
    };

    vector<double> mlpErrors = {
        error100,
        error500,
        error1000,
        error5000,
        error10000
    };

    ResultsExporter exporter;

    exporter.saveTestErrors(
        "Q1_MLP_TestErrors.csv",
        trainingSizes,
        selectedP,
        mlpErrors,
        mapError
    );

    return 0;
}
