@license{
Copyright (c) 2018, Jurgen J. Vinju, Centrum Wiskunde & Informatica (CWI) 
All rights reserved. 
  
Redistribution and use in source and binary forms, with or without modification, are permitted provided that the following conditions are met: 
  
1. Redistributions of source code must retain the above copyright notice, this list of conditions and the following disclaimer. 
  
2. Redistributions in binary form must reproduce the above copyright notice, this list of conditions and the following disclaimer in the documentation and/or other materials provided with the distribution. 
  
THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
}
@synopsis{Machine learning algorithm based on the idea of decision trees with bootstrap aggregation.}
@description{
The point of bootstrap aggregation is to counter over-fitting of the training data by
randomly sub-sampling and letting a set of random trees vote on a test point. This may 
help a bit (it's a kind of squinting your eyes, or zooming out). 

We learned this code from Python examples on <https://machinelearningmastery.com/> by Jason Brownlee
and translated the Python to Rascal. Bootstrap aggregation generates a number of decision trees
based on randomized subsets of the training corpus and then lets the trees vote democratically for
the right response.
}
module analysis::learning::BootstrapAggregation

extend analysis::learning::DecisionTrees;

@synopsis{A set of trees is created by simply subsampling the corpus a number of times}
set[DecTree] buildDecTrees(
    set[Point] corpus,
    int maxDepth = 5,
    int minSize = 10,
    num sampleRatio = 0.2,
    int treeCount = 10)
    = {buildDecTree(subsample(corpus, round(size(corpus) * 1.0 * sampleRatio)), maxDepth, minSize)
      | _ <- [0..treeCount]
      };

@synopsis{Predicion or classification}
@description{
We predict by letting each tree predict individually, and then counting the most popular responses.
note that voting is done in two layers here, one time for each leaf node in each tree, and once to
aggregate the trees' responses
}
set[Response] respond(set[DecTree] trees, Point instance)
    = vote([*respond(t, instance) | t <- trees]);
