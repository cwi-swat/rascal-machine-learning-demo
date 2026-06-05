@doc{
.Synopsis machine learning algorithm based on the idea of decision trees

.Description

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
