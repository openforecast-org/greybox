context("Tests for alm() function");

# A provided occurrence model is used via its fitted values, whatever its response is called
test_that("alm() and stepwise() with an occurrence model on a differently named response", {
    set.seed(41);
    x <- rnorm(100);
    y <- rpois(100, 2) * (runif(100) > 0.4);
    occurrenceModel <- alm(y~x, data.frame(y=y, x=x), distribution="plogis");
    sizesSame <- alm(y~x, data.frame(y=y, x=x), occurrence=occurrenceModel);
    sizesOther <- alm(z~x, data.frame(z=y, x=x), occurrence=occurrenceModel);
    expect_equal(unname(coef(sizesOther)), unname(coef(sizesSame)));
    expect_equal(logLik(sizesOther), logLik(sizesSame));
    expect_s3_class(stepwise(data.frame(errors=y, x=x, x2=rnorm(100)),
                             occurrence=occurrenceModel), "alm");
})

# The provided parameters, with the shape first when it is not provided, give the model of the estimates
test_that("alm() with provided parameters", {
    testModel <- alm(mpg~wt+hp, mtcars, distribution="dgnorm");
    testProvided <- alm(mpg~wt+hp, mtcars, distribution="dgnorm", parameters=testModel$B, fast=TRUE);
    expect_equal(coef(testProvided), coef(testModel));
    expect_equal(nparam(testProvided), nparam(testModel));
    expect_equal(logLik(testProvided), logLik(testModel));
})

# Without newdata, a factor takes its last level, and the numeric variables are forecast
test_that("forecast() of alm() with a factor and no newdata", {
    set.seed(41);
    colour <- factor(sample(c("red","green","blue"), 60, TRUE));
    testData <- data.frame(y=rnorm(60, 50) + 5*(colour=="red"), colour=colour);
    testModel <- alm(y~colour, testData);
    testPredict <- predict(testModel, data.frame(colour=factor(rep(tail(colour,1), 3), levels=levels(colour))));
    expect_equal(suppressWarnings(forecast(testModel, h=3))$mean, testPredict$mean);
})

test_that("forecast() of an ARIMA alm() without explanatory variables", {
    y <- c(2.1, 3.4, 3.0, 4.2, 5.1, 4.8, 5.5, 6.0, 5.8, 6.5, 7.1, 6.8, 7.5, 8.0, 7.8);
    testModel <- alm(y ~ 1, data.frame(y=y), distribution="dnorm", orders=c(1,0,0));
    testForecast <- suppressWarnings(forecast(testModel, h=3, interval="prediction", level=0.9));
    testPredict <- predict(testModel, data.frame(y=rep(NA, 3)), interval="prediction", level=0.9);
    expect_equal(testForecast$mean, testPredict$mean);
    expect_equal(testForecast$lower, testPredict$lower);
    expect_equal(testForecast$upper, testPredict$upper);
})

# The scale estimated with the location is not one of the residual degrees of freedom, as in lm()
test_that("alm() with dnorm has the sigma, vcov and confint of lm()", {
    testModel <- alm(mpg~wt, mtcars, distribution="dnorm");
    lmModel <- lm(mpg~wt, mtcars);
    expect_equal(testModel$df.residual, lmModel$df.residual);
    expect_equal(sigma(testModel), sigma(lmModel));
    expect_equal(vcov(testModel), vcov(lmModel));
    expect_equal(unname(confint(testModel)[,2:3]), unname(confint(lmModel)));
    expect_equal(nparam(testModel), 3);
})
