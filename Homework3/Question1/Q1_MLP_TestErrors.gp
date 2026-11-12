
set terminal pngcairo size 1200,750 enhanced font "Arial,14"
set output "Q1_MLP_TestErrors.png"

set title "MLP Classification Error vs. Training Dataset Size"

set xlabel "Training Dataset Size (N)"
set ylabel "Test Classification Error (%)"

set logscale x 10
set format x "%.0f"

set xrange [80:12000]
set yrange [17:20]

set grid
set key top right

set datafile separator comma

plot "Q1_MLP_TestErrors.csv" using 1:3 every ::1 \
     with linespoints linewidth 3 pointtype 7 pointsize 1.5 \
     title "Trained MLP", \
     "" using 1:4 every ::1 \
     with lines linewidth 2 dashtype 2 \
     title "Theoretical MAP Classifier"
