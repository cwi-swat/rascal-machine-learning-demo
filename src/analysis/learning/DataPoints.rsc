@license{
Copyright (c) 2018, Jurgen J. Vinju, Centrum Wiskunde & Informatica (CWI) 
All rights reserved. 
  
Redistribution and use in source and binary forms, with or without modification, are permitted provided that the following conditions are met: 
  
1. Redistributions of source code must retain the above copyright notice, this list of conditions and the following disclaimer. 
  
2. Redistributions in binary form must reproduce the above copyright notice, this list of conditions and the following disclaimer in the documentation and/or other materials provided with the distribution. 
  
THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
}
module analysis::learning::DataPoints

import analysis::statistics::Frequency;
import util::Math;
import List;
import Set;

@synopsis{Responses can be any data, classification or action associated  with data points.}
@description{
The training set of a learner consists of data points and their association to something
which must be learned. This is called a *Response* here. You can add new kinds of 
responses, but be careful not to include closures since the responses are used for
training usually based on the structural equality of the responses.

Basic classification schemes would attach classes, e.g. `class("Animal")` and
`class("Plant")`. The `silence()` constructor is a default bottom value used for
erroneous situations. More interesting and structured responses are advised, for
example one could introduce an expression language for instructing a robot here,
where the point data would represent telemetry and the expression language could
represent telecommands which are the learned responses to measured circumstances. 
}
data Response
    = class(str name)
    | silence()
    ;

@synopsis{a point is a vector of reals with optionally an associated learned Response.}
@description{
All learners in this library use this specific input type: Point. If your data
is not a vector of reals, then it must first be converted to it. 
}
data Point = point(list[real] vec, Response resp = silence());

@synopsis{Generate a point for testing purposes}
Point arbPoint(int d) = point([arbReal() | _ <- [0..d]]);

@synopsis{Produce a randomized subset by selecting an element at random _count_ many times.}
set[&T] subsample(set[&T] corpus, int count) = {l[arbInt(S)]| _ <- [0..count]}
    when l := [*corpus], S := size(l);


@synopsis{Return the number of dimensions for a point or a set of points.}
@description{
For a set of points it is assumed they all have the same amount of dimensions
}
int dim(Point p) = size(p.vec);
int dim(set[Point] _: {Point h, *_}) = dim(h);
int dim({}) = 0;

private real sqr(real r) = r * r;

@synopsis{A measure of distance (the square root of Euclidean distance in fact).}
@description{
We compute pairwise the square of the absolute distance of each dimension to arrive
at the square of the Euclidian distance between two n-dimensional points.

The dist function is robust against points with different dimensionalities and will
fill the shorter point with .0 values until the dimensions are the same.
}
@memo
real dist(Point p, Point q)
    = ( .0 | it + sqr(abs((p.vec[i] ? .0) - (q.vec[i] ? .0))) | i <- [0..max(size(p.vec), size(q.vec))] );

@synopsis{randomly split a data set into two parts, with `frac` portion associated 
to a training set and the rest of the data moved to a testing set.}
tuple[set[Point] trainers, set[Point] tests] split(set[Point] corpus, num frac) {
    trainers = subsample(corpus, round(frac * size(corpus)));
    tests = corpus - trainers;
    return <trainers, tests>;
}

@synopsis{Split a data-set into k almost equal parts but randomly selected parts}
@description{
This is handy for generating an initial "random" classification into k classes,
or to split a data set for k-fold cross-validation in equal parts.
}
set[set[Point]] kFolds(set[Point] corp, 0) = {};
set[set[Point]] kFolds(set[Point] corp, 1) = { { *corp } };
set[set[Point]] kFolds(set[Point] corp, int k) = { fold, *kFolds(rest, k - 1) }
    when s := size(corp), fold := subsample(corp, s / k), rest := corp - fold;

@synopsis{get the responses that occurs the most in a set of data points}
set[Response] vote({}) = { silence() };
default set[Response] vote(set[Point] points) {
    d = distribution({<p, p.resp>| p <- points});
    m = max(d<1>);
    return {r| r <- d, d[r] == m};
}

@synopsis{return the responses that occur the most}
set[Response] vote(list[Response] responses) {
    d = distribution(responses);
    return d<1,0>[max(d<1>)];
}
