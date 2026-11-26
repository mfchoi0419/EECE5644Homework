set terminal pngcairo size 1000,900 enhanced font "Arial,12"

set datafile separator ","

# Extract the zero-level contour

set contour base
set cntrparam levels discrete 0
unset surface

set table "data/svm_contour.dat"

splot "data/svm_boundary.csv" using 1:2:3

unset table
unset contour
set surface

# Plot testing samples and decision boundary

set output "plots/svm_decision_boundary.png"

set title "SVM Decision Boundary - Testing Dataset"

set xlabel "x1"
set ylabel "x2"

set xrange [-8:8]
set yrange [-8:8]

set size ratio -1
set grid
set key top right

plot "data/svm_predictions.csv" \
    using 1:($3 == -1 ? $2 : 1/0) \
    with points pt 7 ps 0.3 lc rgb "blue" title "Class -1", \
    "" using 1:($3 == 1 ? $2 : 1/0) \
    with points pt 7 ps 0.3 lc rgb "red" title "Class +1", \
    "data/svm_contour.dat" using 1:2 \
    with lines lw 3 lc rgb "black" title "Decision Boundary"

unset output