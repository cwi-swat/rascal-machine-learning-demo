@license{
Copyright (c) 2018, Jurgen J. Vinju, Centrum Wiskunde & Informatica (CWI) 
All rights reserved. 
  
Redistribution and use in source and binary forms, with or without modification, are permitted provided that the following conditions are met: 
  
1. Redistributions of source code must retain the above copyright notice, this list of conditions and the following disclaimer. 
  
2. Redistributions in binary form must reproduce the above copyright notice, this list of conditions and the following disclaimer in the documentation and/or other materials provided with the distribution. 
  
THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
}
@synopsis{machine learning algorithm based on kMeans clustering.}
@description{

We learned this algorithm from the description on Wikipedia <https://en.wikipedia.org/wiki/K-means_clustering> and coded 
it in Rascal.
}
module analysis::learning::KMeans

extend analysis::learning::DataPoints;

alias Clusters = set[set[Point]];

@synopsis{Computes the average of all dimensions of all points}
@description{
A centroid is the "average" or "middle" point of a set of points, composed as the
pairwise mean value of all points for each dimenions.
}
@memo
private
Point centroid(set[Point] cl)
    = point([sum([p.vec[i] | p <- cl]) / size(cl) | i <- [0..dim(cl)]]);

@synopsis{Simple partition simply breaks the input up in almost even parts, in order of appearance}

@description{
This partioning algorithm serves as a demonstration of what an initial partioning in clusters
should do before the kmeans algorithm is applied.

The current algorithm is not very smart and will lead to longer running times if kmeans
is applied to it, because the chances are that many points have to be moved to new clusters
in many iterations before the optimum is reached.

The advice is to create your own partioning function. Such a function would first guess
a set of initial centroids using any distribution (using knowledge on the input data), 
and then sample efficiently sample around these centroids using another 
distribution function.
}
Clusters simplePartition(set[Point] cl, int k) = kFolds(cl, k);

@memo
private
rel[Point centroid, Point point] centroids(Clusters clusters)
    = {<c, p>| cl <- clusters, c := centroid(cl), p <- cl};

@synopsis{Kmeans optimizes the initial arbitrary clustering by reassigning points to a nearest averaged middle point for each cluster (centroid).}
@description{
The efficiency of kmeans is greatly influenced by the initial clustering provided. The closer
the initial cluster is to the optimum which kmeans computes, the fewer steps it takes to reach it.

Kmeans will return no more clusters than the initial clustering, but it may return fewer
clusters. This may happen when the final elements in a cluster are closer to another centroid
than they were to the previous centroid of that cluster: then one cluster completely eats up another.
It's an indication that the initial amount of clusters was not appropriate for the input data, 
but it can also happen accidentally in weird cases when the initial clustering is completely 
unbalanced.
}
Clusters kmeans(Clusters initial) {
    // we assign each point to a cluster, identified by its current centroid
    assignment = centroids(initial);
    
    solve(assignment) {
        // the current centroids are used to index each cluster for each iteration
        cs = assignment<0>;
        
        // we find which other cluster is currently closer for each point in each cluster:
        movement = {<( c | dist(d, p) < dist(it, p) ? d : it | d <- cs ), p>| c <- cs, p <- assignment[c]};
        
        // then we compute for each new cluster what the new centroid should be
        assignment = {<nc, p>| c <- cs, cl := movement[c], cl != {}, nc := centroid(cl), p <- cl};
    }
    
    // no data point should have been lost
    assert {*cl| cl <- initial} == {*assignment[cl]| cl <- assignment<0>};
    
    // drop the centroids and simply return a set of clusters
    return {assignment[cl]| cl <- assignment<0>};
}

@doc{
.Synopsis find the closest cluster to the given instance and return its most frequent responses.
}
set[Response] respond(Clusters clusters, Point instance) {
    assignment = centroids(clusters);
    cs = assignment<centroid>;
    closest = ( getOneFrom(cs) | dist(c, instance) < dist(it, instance) ? c : it | c <- cs );
    return vote(assignment[closest]);
}
