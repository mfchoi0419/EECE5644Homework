set terminal pngcairo size 1200,800 enhanced font "Arial,12"

set datafile separator ","

set output "plots/svm_cv_results.png"

set title "SVM 10-Fold Cross-Validation Error"

set xlabel "Box Constraint (C)"
set ylabel "Gaussian Kernel Width"
set zlabel "Validation Error (%)"

set logscale x
set logscale y

set grid
set view 60,30

set palette defined (0 "blue", 0.5 "yellow", 1 "red")

set cblabel "Validation Error (%)"

splot "data/svm_cv_results.csv" using 1:2:($4*100) \
    with points pt 7 ps 3 palette title "Validation Error"

unset output