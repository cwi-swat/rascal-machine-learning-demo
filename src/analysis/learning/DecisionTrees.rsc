@license{
Copyright (c) 2018, Jurgen J. Vinju, Centrum Wiskunde & Informatica (CWI) 
All rights reserved. 
  
Redistribution and use in source and binary forms, with or without modification, are permitted provided that the following conditions are met: 
  
1. Redistributions of source code must retain the above copyright notice, this list of conditions and the following disclaimer. 
  
2. Redistributions in binary form must reproduce the above copyright notice, this list of conditions and the following disclaimer in the documentation and/or other materials provided with the distribution. 
  
THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
}
@synopsis{machine learning algorithm based on the idea of decision trees}
@description{

We learned this code from Python examples on <https://machinelearningmastery.com/> by Jason Brownlee
and translated the Python to Rascal.
}
module analysis::learning::DecisionTrees

import analysis::learning::DataPoints;
import analysis::statistics::Inference;
import analysis::statistics::Frequency;
import List;
import Set;
import util::Math;

data DecTree
    = split(int dim, real pivot, DecTree lhs, DecTree rhs)
    | end(set[Point] cluster)
    ;

private
DecTree split(int dim, real pivot, set[Point] corpus)
    = split(dim, pivot, end(lhs), end(corpus - lhs))
    when lhs := {p| p <- corpus, p.vec[dim] < pivot};

@synopsis{Computes how even the classes are distributed between the left and right parts of the candidate tree.}
@description{
The gini coefficient measures the normalized distance between a completely "fair" uniform distribution and
the actual distribution. 0 means it's perfectly fair and 1 means it's perfectly unfair.
}
private real gini(DecTree cand, set[Response] classes) {
    if (cand.lhs.cluster == {} || cand.rhs.cluster == {}) {
        return 1.0;
    }
    real sqr(real r) = r * r;
    
    int count(set[Point] corpus, Response ref) = ( 0 | it + 1 | p <- corpus, p.resp == ref );
    
    real score(set[Point] corpus)
        = ( 0.0 | it + sqr(count(corpus, cl) / (1.000 * S)) | S := size(corpus), cl <- classes );
    
    total = size(cand.lhs.cluster) + size(cand.rhs.cluster);
    
    return
        (1.0 - score(cand.lhs.cluster)) * (size(cand.lhs.cluster) / total) +
        (1.0 - score(cand.rhs.cluster)) * (size(cand.rhs.cluster) / total);
}

DecTree buildDecTree(set[Point] corpus, int maxDepth = 5, int minSize = 10)
    = buildDecTree(corpus, maxDepth, minSize);

public DecTree buildDecTree(set[Point] corpus, 0, int _) = end(corpus);
public DecTree buildDecTree(set[Point] corpus, int _, int minSize) = end(corpus)
    when size(corpus) <= minSize;

@memo
public default DecTree buildDecTree(set[Point] corpus, int md, int ms) {
    classes = {p.resp| p <- corpus};
    init = split(0, 0.0, end({}), end({}));
    
    // has a worst gini of 1.0 due to empty sets
    // this is a brute-force search for a best splitting pivot (dimension & element)
    // for the current corpus. The pivot which distributes the responses (classes) best
    // over the left and right sides of the new tree, wins.
    best
        = ( init
          | gini(n, classes) < gini(it, classes) ? n : it
          | dim <- [0..dim(corpus)], pivot <- corpus, n := split(dim, pivot.vec[dim], corpus)
          );
    
    // the current split is best, now we recursively split the left and right sides again
    // until the corpus is too small to split or until the max depth of the tree has been reached
    best.lhs = buildDecTree(best.lhs.cluster, md - 1, ms);
    best.rhs = buildDecTree(best.rhs.cluster, md - 1, ms);
    return best;
}

@synopsis{Prediction is a matter of a binary search through the tree, and letting the cluster at the leaf node respond by voting}
set[Response] respond(end(set[Point] cluster), Point _) = vote(cluster);
set[Response] respond(split(int dim, real pivot, DecTree lhs, DecTree rhs), Point instance)
    = instance.vec[dim] < pivot ? respond(lhs, instance) : respond(rhs, instance);
