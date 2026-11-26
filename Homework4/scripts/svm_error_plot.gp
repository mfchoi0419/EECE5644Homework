set terminal pngcairo size 1000,900 enhanced font "Arial,12"

set datafile separator ","

set output "plots/svm_classification_errors.png"

set title "SVM Testing Classification Errors"

set xlabel "x1"
set ylabel "x2"

set xrange [-8:8]
set yrange [-8:8]

set size ratio -1
set grid
set key top right

plot "data/svm_predictions.csv" \
    using 1:($5 == 1 ? $2 : 1/0) \
    with points pt 7 ps 0.3 lc rgb "gray" title "Correct", \
    "" using 1:($5 == 0 ? $2 : 1/0) \
    with points pt 7 ps 0.6 lc rgb "red" title "Incorrect", \
    "data/svm_contour.dat" using 1:2 \
    with lines lw 3 lc rgb "black" title "Decision Boundary"

unset output