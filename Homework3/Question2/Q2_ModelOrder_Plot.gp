# Question 2: GMM Model Order Selection

set datafile separator ","

set terminal pngcairo size 1200,750 enhanced font "Arial,14"
set output "Q2_ModelOrder_Frequencies.png"

set title "GMM Model Order Selection Using 10-Fold Cross-Validation"
set xlabel "Number of Gaussian Components (K)"
set ylabel "Selection Frequency (Out of 100 Repetitions)"

set xrange [0.5:10.5]
set yrange [0:105]
set xtics 1,1,10
set ytics 0,10,100

set grid ytics
set key top right

set style data histograms
set style histogram clustered gap 1
set style fill solid 0.85 border -1
set boxwidth 0.8

plot "Q2_ModelOrder_Frequencies.csv" using 2:xtic(1) title "N = 10", \
     "" using 3 title "N = 100", \
     "" using 4 title "N = 1000", \

unset output