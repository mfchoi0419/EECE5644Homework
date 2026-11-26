set terminal pngcairo size 1000,900 enhanced font "Arial,12"

set datafile separator ","
set xlabel "x1"
set ylabel "x2"

set xrange [-8:8]
set yrange [-8:8]
set size ratio -1

set grid
set key top right

# Training Dataset

set output "plots/training_data.png"
set title "Training Dataset (N = 1000)"

plot "data/training.csv" using 1:($3 == -1 ? $2 : 1/0) \
    with points pt 7 ps 0.6 lc rgb "blue" title "Class -1", \
    "" using 1:($3 == 1 ? $2 : 1/0) \
    with points pt 7 ps 0.6 lc rgb "red" title "Class +1"

# Testing Dataset

set output "plots/testing_data.png"
set title "Testing Dataset (N = 10000)"

plot "data/testing.csv" using 1:($3 == -1 ? $2 : 1/0) \
    with points pt 7 ps 0.3 lc rgb "blue" title "Class -1", \
    "" using 1:($3 == 1 ? $2 : 1/0) \
    with points pt 7 ps 0.3 lc rgb "red" title "Class +1"

unset output