@license{
Copyright (c) 2018, Jurgen J. Vinju, Centrum Wiskunde & Informatica (CWI) 
All rights reserved. 
  
Redistribution and use in source and binary forms, with or without modification, are permitted provided that the following conditions are met: 
  
1. Redistributions of source code must retain the above copyright notice, this list of conditions and the following disclaimer. 
  
2. Redistributions in binary form must reproduce the above copyright notice, this list of conditions and the following disclaimer in the documentation and/or other materials provided with the distribution. 
  
THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
}
@synopsis{Example application of different machine learning algorithms to a typical dataset.}
@description{
The example data is from the [UCI Machine Learning Repository](http://archive.ics.uci.edu/ml), by Dua Dheeru and Efi Karra Taniskidou of
University of California, Irvine, School of Information and Computer Sciences.

Example inspired by <https://machinelearningmastery.com/> by Jason Brownlee.
}
module analysis::learning::example::Banknote

import analysis::learning::example::TestAlgorithms;
import analysis::learning::DataPoints;
import lang::csv::IO;

alias Banknote 
  = rel[real variance, real skewness, real curtosis, real entropy, int class];

data Response = class(int number);
  
void banknoteDemo() {
  raw = readCSV(#Banknote, |project://rascal-machine-learning-demo/src/analysis/learning/example/banknote.csv|);
  
  points = {point([d.variance, d.skewness, d.curtosis, d.entropy], resp=class(d.class)) | d <- raw};

  testAlgorithmAccuracy(points);
}