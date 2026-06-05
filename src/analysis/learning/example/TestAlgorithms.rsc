@license{
Copyright (c) 2018, Jurgen J. Vinju, Centrum Wiskunde & Informatica (CWI) 
All rights reserved. 
  
Redistribution and use in source and binary forms, with or without modification, are permitted provided that the following conditions are met: 
  
1. Redistributions of source code must retain the above copyright notice, this list of conditions and the following disclaimer. 
  
2. Redistributions in binary form must reproduce the above copyright notice, this list of conditions and the following disclaimer in the documentation and/or other materials provided with the distribution. 
  
THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
}
module analysis::learning::example::TestAlgorithms

import analysis::learning::DataPoints;
import analysis::learning::KMeans;
import analysis::learning::KNearestNeighbors;
import analysis::learning::DecisionTrees;
import analysis::learning::BootstrapAggregation;
import analysis::learning::RandomForest;

import analysis::statistics::Descriptive;

import util::Math;
import IO;
import Set;
import List;

data Algorithm[&M] = algorithm(str name, &M(set[Point]) train, set[Response](&M, Point) predict);

list[Algorithm[value]] algorithms
    = [
          algorithm(
              "kMeans", set[set[Point]] (set[Point] trainers){ return kmeans(simplePartition(trainers, 5)); },
              set[Response] (set[set[Point]] clusters, Point p) {
              return respond(clusters, p);
          }),
          algorithm(
              "kNN", set[Point] (set[Point] trainers){ return trainers; },
              set[Response] (set[Point] corpus, Point p) {
              return respond(corpus, p, 5);
          }),
          algorithm(
              "Decision Tree", DecTree (set[Point] trainers){ return buildDecTree(trainers, maxDepth = 5, minSize = 10); },
              set[Response] (DecTree t, Point p) {
              return respond(t, p);
          }),
          algorithm(
              "Bagged Decision Trees", set[DecTree] (set[Point] trainers){ return buildDecTrees(trainers, maxDepth = 5, minSize = 10); },
              set[Response] (set[DecTree] f, Point p) {
              return respond(f, p);
          }),
          algorithm(
              "Random Forest", set[DecTree]
                               (set[Point] trainers){
                                   return
                                       buildRandomForest(
                                           trainers, maxDepth = 5, minSize = 10, sampleRatio = 0.5, treeCount = 20, featureCount = dim(trainers) / 2
                                       );
                               },
              set[Response] (set[DecTree] f, Point p) {
              return respond(f, p);
          })
      ];

void testAlgorithmAccuracy(set[Point] corpus, int repeats = 3) {
    println(
        "Running <size(algorithms)> algorithms, each <repeats> times on randomly split data."
    );
    
    result = algList :for (Algorithm[&M] a <- algorithms) {
                 accuracy = roundList :for (i <- [0..repeats]) {
                                pref = "Round <i + 1>/<repeats>:";
                                
                                <trainers, tests> = split(corpus, 2r3);
                                println(
                                    "<pref> Split the corpus of <size(corpus)> elements into a training set (<size(trainers)>) and a test set (<size(tests)>)."
                                );
                                
                                println("<pref> Training <a.name> using <size(trainers)> points");
                                m = a.train(corpus);
                                
                                println("<pref> Testing <a.name> on <size(tests)> points");
                                append roundList : ( 0 | r == t.resp ? it + 1 : it | t <- tests, {r, *_} := a.predict(m, t) );
                            }
                 
                 println(
                     "Reporting <a.name> average of <repeats> rounds: <round(mean(accuracy))>% accurate"
                 );
                 append algList : <a.name, round(mean(accuracy))>;
             }
    
    println(
        "------------------------
        'Done testing algorithms:
        '<for (<alg, acc> <- result) {><acc>% using <alg>
        '<}>"
    );
}
