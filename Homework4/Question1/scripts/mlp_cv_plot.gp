set terminal pngcairo size 1200,800 enhanced font "Arial,12"

set datafile separator ","

set output "plots/mlp_cv_results.png"

set title "MLP 10-Fold Cross-Validation Error"

set xlabel "Number of Hidden Neurons"
set ylabel "Classification Error (%)"

set logscale x 2

set xtics (1, 2, 4, 8, 16, 32, 64)

set grid
set key top right

plot "data/mlp_cv_results.csv" \
    using 1:($2*100) \
    with linespoints lw 2 pt 7 ps 1.5 \
    lc rgb "blue" title "Training Error", \
    "" using 1:($3*100) \
    with linespoints lw 2 pt 7 ps 1.5 \
    lc rgb "red" title "Validation Error"

unset output