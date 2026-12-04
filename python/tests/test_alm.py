"""Tests for formula parser and ALM model."""

import numpy as np
import pytest
from greybox.formula import formula, expand_formula
from greybox.alm import ALM
from greybox.pointlik import point_lik
from scipy.special import erfc


def my_transform(x):
    """Custom transformation function for testing."""
    return x * 2


def transform_a(x):
    """Custom transformation function A for testing."""
    return x + 10


def transform_b(x):
    """Custom transformation function B for testing."""
    return x * 2


class TestFormula:
    """Tests for formula parser."""

    def test_formula_with_response(self):
        """Test formula with response variable."""
        data = {"y": [1, 2, 3], "x1": [4, 5, 6], "x2": [7, 8, 9]}
        y, X = formula("y ~ x1 + x2", data)

        assert np.array_equal(y, np.array([1, 2, 3]))
        assert X.shape == (3, 3)
        X_np = np.asarray(X)
        assert np.all(X_np[:, 0] == 1)
        assert np.array_equal(X_np[:, 1], np.array([4, 5, 6]))
        assert np.array_equal(X_np[:, 2], np.array([7, 8, 9]))

    def test_formula_without_response(self):
        """Test formula without response variable."""
        data = {"y": [1, 2, 3], "x1": [4, 5, 6], "x2": [7, 8, 9]}
        X = formula("~ x1 + x2", data, return_type="X")

        assert X.shape == (3, 3)
        X_np = np.asarray(X)
        assert np.all(X_np[:, 0] == 1)
        assert np.array_equal(X_np[:, 1], np.array([4, 5, 6]))
        assert np.array_equal(X_np[:, 2], np.array([7, 8, 9]))

    def test_formula_intercept_only(self):
        """Test formula with intercept only."""
        data = {"y": [1, 2, 3], "x1": [4, 5, 6]}
        y, X = formula("y ~ 1", data)

        assert np.array_equal(y, np.array([1, 2, 3]))
        assert X.shape == (3, 1)
        X_np = np.asarray(X)
        assert np.all(X_np == 1)

    def test_formula_terms(self):
        """Test formula terms extraction."""
        data = {"y": [1, 2, 3], "x1": [4, 5, 6]}
        terms = formula("y ~ x1", data, return_type="terms")

        assert terms == ["x1"]

    def test_formula_trend_not_in_data(self):
        """Test formula with trend not in data - should auto-generate."""
        data = {"y": [1, 2, 3, 4, 5], "x": [1, 2, 3, 4, 5]}
        y, X = formula("y ~ x + trend", data)

        assert y is not None
        assert X.shape == (5, 3)
        X_np = np.asarray(X)
        np.testing.assert_array_equal(X_np[:, 2], np.array([1, 2, 3, 4, 5]))

    def test_formula_trend_in_data(self):
        """Test formula with trend in data - should use provided values."""
        data = {
            "y": [1, 2, 3, 4, 5],
            "x": [1, 2, 3, 4, 5],
            "trend": [10, 20, 30, 40, 50],
        }
        y, X = formula("y ~ x + trend", data)

        assert X.shape == (5, 3)
        X_np = np.asarray(X)
        np.testing.assert_array_equal(X_np[:, 2], np.array([10, 20, 30, 40, 50]))

    def test_formula_log_y(self):
        """Test formula with log(y) on LHS."""
        data = {"y": [1, 2, 3, 4, 5], "x": [1, 2, 3, 4, 5]}
        y, X = formula("log(y) ~ x", data)

        expected_y = np.log([1, 2, 3, 4, 5])
        np.testing.assert_array_almost_equal(y, expected_y)

    def test_formula_polynomial(self):
        """Test formula with polynomial terms, protected by I() as in R."""
        data = {"y": [1, 2, 3, 4, 5], "x": [1, 2, 3, 4, 5]}
        y, X = formula("y ~ x + I(x^2) + I(x^3)", data)

        assert X.shape == (5, 4)
        X_np = np.asarray(X)
        np.testing.assert_array_equal(X_np[:, 2], np.array([1, 4, 9, 16, 25]))  # x^2
        np.testing.assert_array_equal(X_np[:, 3], np.array([1, 8, 27, 64, 125]))  # x^3

    def test_formula_power_of_term(self):
        """Without I(), x^2 is the crossing of x with itself, x, as in R."""
        data = {"y": [1, 2, 3, 4, 5], "x": [1, 2, 3, 4, 5]}
        y, X = formula("y ~ x^2 + x^3", data)

        assert list(X.columns) == ["(Intercept)", "x"]
        np.testing.assert_array_equal(X["x"], data["x"])

    def test_formula_log_x(self):
        """Test formula with log(x) transformation."""
        data = {"y": [1, 2, 3, 4, 5], "x": [1, 2, 3, 4, 5]}
        y, X = formula("y ~ log(x)", data)

        expected_log_x = np.log([1, 2, 3, 4, 5])
        X_np = np.asarray(X)
        np.testing.assert_array_almost_equal(X_np[:, 1], expected_log_x)

    def test_formula_sqrt(self):
        """Test formula with sqrt transformation."""
        data = {"y": [1, 2, 3, 4, 5], "x": [1, 2, 3, 4, 5]}
        y, X = formula("y ~ sqrt(x)", data)

        expected_sqrt_x = np.sqrt([1, 2, 3, 4, 5])
        X_np = np.asarray(X)
        np.testing.assert_array_almost_equal(X_np[:, 1], expected_sqrt_x)

    def test_formula_I_protected(self):
        """Test formula with I() protected expression."""
        data = {"y": [1, 2, 3, 4, 5], "x": [1, 2, 3, 4, 5]}
        y, X = formula("y ~ I(x^2)", data)

        assert X.shape == (5, 2)
        X_np = np.asarray(X)
        np.testing.assert_array_equal(X_np[:, 1], np.array([1, 4, 9, 16, 25]))

    def test_expand_formula(self):
        """Test formula expansion."""
        expanded = expand_formula("y ~ x1 * x2")
        assert "x1:x2" in expanded

    def test_formula_custom_function(self):
        """Test formula with a user-defined custom function."""
        data = {"y": [1, 2, 3, 4, 5], "x": [1, 2, 3, 4, 5]}
        y, X = formula("y ~ my_transform(x)", data)

        expected = np.array([2, 4, 6, 8, 10])
        X_np = np.asarray(X)
        np.testing.assert_array_equal(X_np[:, 1], expected)

    def test_formula_imported_function(self):
        """Test formula with a function imported from scipy.special."""
        data = {"y": [1, 2, 3, 4, 5], "x": [0.5, 1.0, 1.5, 2.0, 2.5]}
        y, X = formula("y ~ erfc(x)", data)

        expected = erfc([0.5, 1.0, 1.5, 2.0, 2.5])
        X_np = np.asarray(X)
        np.testing.assert_array_almost_equal(X_np[:, 1], expected)

    def test_formula_custom_function_lhs(self):
        """Test formula with custom function on LHS (response variable)."""
        data = {"y": [1, 2, 3, 4, 5], "x": [1, 2, 3, 4, 5]}
        y, X = formula("my_transform(y) ~ x", data)

        expected_y = np.array([2, 4, 6, 8, 10])
        np.testing.assert_array_equal(y, expected_y)

    def test_formula_custom_function_I_wrapper(self):
        """Test formula with I() wrapper containing custom function."""
        data = {"y": [1, 2, 3, 4, 5], "x": [1, 2, 3, 4, 5]}
        y, X = formula("y ~ I(my_transform(x))", data)

        expected = np.array([2, 4, 6, 8, 10])
        X_np = np.asarray(X)
        np.testing.assert_array_equal(X_np[:, 1], expected)

    def test_formula_multiple_custom_functions(self):
        """Test formula with multiple custom functions."""
        data = {"y": [1, 2, 3, 4, 5], "x": [1, 2, 3, 4, 5]}
        y, X = formula("y ~ transform_a(x) + transform_b(x)", data)

        X_np = np.asarray(X)
        np.testing.assert_array_equal(X_np[:, 1], np.array([11, 12, 13, 14, 15]))
        np.testing.assert_array_equal(X_np[:, 2], np.array([2, 4, 6, 8, 10]))

    def test_formula_unknown_function_error(self):
        """Test that unknown functions raise a helpful error."""
        data = {"y": [1, 2, 3], "x": [1, 2, 3]}

        with pytest.raises(ValueError) as excinfo:
            formula("y ~ nonexistent_func(x)", data)

        assert "Unknown function 'nonexistent_func'" in str(excinfo.value)
        assert "not a callable function" not in str(excinfo.value)


class TestALM:
    """Tests for ALM model."""

    def test_alm_fit_predict(self):
        """Test ALM model fit and predict."""
        data = {
            "y": [1.0, 2.0, 3.0, 4.0, 5.0],
            "x1": [1.0, 2.0, 3.0, 4.0, 5.0],
            "x2": [2.0, 3.0, 4.0, 5.0, 6.0],
        }
        y, X = formula("y ~ x1 + x2", data)

        model = ALM(distribution="dnorm", loss="likelihood")
        model.fit(X, y)

        assert model.intercept_ is not None
        assert model.coef is not None
        assert model.scale is not None
        assert model.log_lik is not None
        assert model.aic is not None

        y_pred = model.predict(X)
        assert y_pred.mean.shape == y.shape

    def test_alm_get_params(self):
        """Test ALM get_params."""
        model = ALM(distribution="dgamma", loss="MSE")
        params = model.get_params()

        assert params["distribution"] == "dgamma"
        assert params["loss"] == "MSE"

    def test_alm_set_params(self):
        """Test ALM set_params."""
        model = ALM()
        model.set_params(distribution="dlogis", loss="MAE")

        assert model.distribution == "dlogis"
        assert model.loss == "MAE"

    def test_alm_score(self):
        """Test ALM score method."""
        data = {
            "y": [1.0, 2.0, 3.0, 4.0, 5.0],
            "x1": [1.0, 2.0, 3.0, 4.0, 5.0],
            "x2": [2.0, 3.0, 4.0, 5.0, 6.0],
        }
        y, X = formula("y ~ x1 + x2", data)

        model = ALM(distribution="dnorm", loss="likelihood")
        model.fit(X, y)

        score_mse = model.score(X, y, metric="MSE")
        score_r2 = model.score(X, y, metric="R2")

        assert score_mse >= 0
        assert score_r2 <= 1.1

    def test_alm_repr(self):
        """Test ALM repr."""
        model = ALM(distribution="dnorm", loss="likelihood")
        repr_str = repr(model)

        assert "ALM" in repr_str
        assert "dnorm" in repr_str
        assert "fitted=False" in repr_str

        # Fitted model repr
        data = {
            "y": [1.0, 2.0, 3.0, 4.0, 5.0],
            "x1": [1.0, 2.0, 3.0, 4.0, 5.0],
        }
        y, X = formula("y ~ x1", data)
        model.fit(X, y)
        repr_str = repr(model)
        assert "fitted=True" in repr_str
        assert "dnorm" in repr_str

    def test_alm_nlopt_kargs(self, mtcars):
        """Test ALM with custom nlopt_kargs."""
        data = mtcars.to_dict(orient="list")

        y, X = formula("mpg ~ wt", data)

        model = ALM(
            distribution="dnorm",
            loss="likelihood",
            nlopt_kargs={
                "algorithm": "NLOPT_LN_SBPLX",
                "maxeval": 100,
                "xtol_rel": 1e-4,
            },
        )
        model.fit(X, y)

        assert model.intercept_ is not None
        assert model.coef is not None
        assert model.log_lik is not None
        assert model.nlopt_result_ is not None


class TestALMProperties:
    """Tests for ALM properties."""

    @pytest.fixture
    def mtcars_data(self, mtcars):
        """Load mtcars data."""
        return mtcars.to_dict(orient="list")

    def test_alm_nobs(self, mtcars_data):
        """Test ALM nobs property."""
        data = mtcars_data
        y, X = formula("mpg ~ wt", data)

        model = ALM(distribution="dnorm", loss="likelihood")
        model.fit(X, y)

        assert model.nobs == 32

    def test_alm_nparam(self, mtcars_data):
        """Test ALM nparam property."""
        data = mtcars_data
        y, X = formula("mpg ~ wt", data)

        model = ALM(distribution="dnorm", loss="likelihood")
        model.fit(X, y)

        assert model.nparam == 3

    def test_alm_nparam_without_scale(self, mtcars_data):
        """Test ALM nparam for distributions without scale."""
        data = mtcars_data
        y, X = formula("carb ~ wt", data)

        model = ALM(distribution="dpois", loss="likelihood")
        model.fit(X, y)

        assert model.nparam == 2

    def test_alm_sigma(self, mtcars_data):
        """Test ALM sigma property."""
        data = mtcars_data
        y, X = formula("mpg ~ wt", data)

        model = ALM(distribution="dnorm", loss="likelihood")
        model.fit(X, y)

        # The scale is not counted in the degrees of freedom, as in lm()
        n = len(y)
        k = model._n_features
        expected_sigma = np.sqrt(np.sum(model.residuals_**2) / (n - k))
        np.testing.assert_allclose(model.sigma, expected_sigma)
        assert model.df_residual_ == n - k
        assert model.nparam == k + 1

    def test_alm_residuals(self, mtcars_data):
        """Test ALM residuals property."""
        data = mtcars_data
        y, X = formula("mpg ~ wt", data)

        model = ALM(distribution="dnorm", loss="likelihood")
        model.fit(X, y)

        residuals = model.residuals
        assert residuals is not None
        assert len(residuals) == 32

    def test_alm_fitted(self, mtcars_data):
        """Test ALM fitted property."""
        data = mtcars_data
        y, X = formula("mpg ~ wt", data)

        model = ALM(distribution="dnorm", loss="likelihood")
        model.fit(X, y)

        fitted = model.fitted
        assert fitted is not None
        assert len(fitted) == 32

    def test_alm_log_lik(self, mtcars_data):
        """Test ALM log_lik property."""
        data = mtcars_data
        y, X = formula("mpg ~ wt", data)

        model = ALM(distribution="dnorm", loss="likelihood")
        model.fit(X, y)

        assert model.log_lik is not None
        np.testing.assert_allclose(model.log_lik, model.log_lik)

    def test_alm_actuals(self, mtcars_data):
        """Test ALM actuals property."""
        data = mtcars_data
        y, X = formula("mpg ~ wt", data)

        model = ALM(distribution="dnorm", loss="likelihood")
        model.fit(X, y)

        actuals = model.actuals
        assert actuals is not None
        assert len(actuals) == 32

    def test_alm_formula(self, mtcars_data):
        """Test ALM formula property."""
        data = mtcars_data
        y, X = formula("mpg ~ wt", data)

        model = ALM(distribution="dnorm", loss="likelihood")
        model.fit(X, y, formula="mpg ~ wt")

        assert model.formula == "mpg ~ wt"

    def test_alm_formula_none(self, mtcars_data):
        """Test ALM formula property when not provided."""
        data = mtcars_data
        y, X = formula("mpg ~ wt", data)

        model = ALM(distribution="dnorm", loss="likelihood")
        model.fit(X, y)

        assert model.formula is None


class TestALMSummary:
    """Tests for ALM summary method."""

    @pytest.fixture
    def mtcars_data(self, mtcars):
        """Load mtcars data."""
        return mtcars.to_dict(orient="list")

    def test_alm_summary(self, mtcars_data):
        """Test ALM summary method."""
        data = mtcars_data
        y, X = formula("mpg ~ wt", data)

        model = ALM(distribution="dnorm", loss="likelihood")
        model.fit(X, y)

        summary = model.summary()

        assert summary is not None
        assert hasattr(summary, "coefficients")
        assert hasattr(summary, "se")
        assert hasattr(summary, "t_stat")
        assert hasattr(summary, "p_value")
        assert hasattr(summary, "lower_ci")
        assert hasattr(summary, "upper_ci")
        assert len(summary.coefficients) == 2

    def test_alm_summary_with_level(self, mtcars_data):
        """Test ALM summary with custom confidence level."""
        data = mtcars_data
        y, X = formula("mpg ~ wt", data)

        model = ALM(distribution="dnorm", loss="likelihood")
        model.fit(X, y)

        summary = model.summary(level=0.99)

        assert summary is not None


class TestALMConfint:
    """Tests for ALM confint method."""

    @pytest.fixture
    def mtcars_data(self, mtcars):
        """Load mtcars data."""
        return mtcars.to_dict(orient="list")

    def test_alm_confint(self, mtcars_data):
        """Test ALM confint method."""
        data = mtcars_data
        y, X = formula("mpg ~ wt", data)

        model = ALM(distribution="dnorm", loss="likelihood")
        model.fit(X, y)

        ci = model.confint()

        assert ci is not None
        assert ci.shape == (2, 2)

    def test_alm_confint_custom_level(self, mtcars_data):
        """Test ALM confint with custom level."""
        data = mtcars_data
        y, X = formula("mpg ~ wt", data)

        model = ALM(distribution="dnorm", loss="likelihood")
        model.fit(X, y)

        ci = model.confint(level=0.99)

        assert ci is not None

    def test_alm_confint_specific_params(self, mtcars_data):
        """Test ALM confint for specific parameters."""
        data = mtcars_data
        y, X = formula("mpg ~ wt", data)

        model = ALM(distribution="dnorm", loss="likelihood")
        model.fit(X, y)

        ci = model.confint(parm=1)

        assert ci is not None
        assert ci.shape == (1, 2)


class TestALMMtcars:
    """Tests comparing Python ALM with R alm() using mtcars dataset.

    Note: For normal distribution (dnorm), likelihood and MSE give the same
    results because they are equivalent for Gaussian errors.
    """

    @pytest.fixture
    def mtcars_data(self, mtcars):
        """Load mtcars data."""
        return mtcars.to_dict(orient="list")

    def test_alm_mtcars_dnorm(self, mtcars_data):
        """Test ALM with mtcars: mpg ~ wt, dnorm, likelihood.

        R results:
        - Intercept: 37.29
        - wt: -5.34
        - scale: 8.70 (sigma^2)
        - log-likelihood: -80.01
        """
        data = mtcars_data
        y, X = formula("mpg ~ wt", data)

        model = ALM(
            distribution="dnorm", loss="likelihood", nlopt_kargs={"maxeval": 1000}
        )
        model.fit(X, y)

        np.testing.assert_allclose(
            model.intercept_, 37.29, rtol=1e-1, err_msg="Intercept doesn't match R"
        )
        np.testing.assert_allclose(
            model.coef[0], -5.34, rtol=1e-1, err_msg="wt coefficient doesn't match R"
        )
        np.testing.assert_allclose(
            model.scale, 8.70, rtol=2e-1, err_msg="Scale doesn't match R"
        )
        np.testing.assert_allclose(
            model.log_lik, -80.01, rtol=1e-1, err_msg="Log-likelihood doesn't match R"
        )

    def test_alm_mtcars_dnorm_two_predictors(self, mtcars_data):
        data = mtcars_data
        """Test ALM with mtcars: mpg ~ wt + hp, dnorm, likelihood.

        R results:
        - Intercept: 37.23
        - wt: -3.88
        - hp: -0.032
        - scale: 6.10 (sigma^2)
        - log-likelihood: -74.33
        """
        data = mtcars_data
        y, X = formula("mpg ~ wt + hp", data)

        model = ALM(
            distribution="dnorm", loss="likelihood", nlopt_kargs={"maxeval": 1000}
        )
        model.fit(X, y)

        np.testing.assert_allclose(
            model.intercept_, 37.23, rtol=1e-1, err_msg="Intercept doesn't match R"
        )
        np.testing.assert_allclose(
            model.coef[0], -3.88, rtol=1e-1, err_msg="wt coefficient doesn't match R"
        )
        np.testing.assert_allclose(
            model.coef[1], -0.032, rtol=2e-1, err_msg="hp coefficient doesn't match R"
        )
        np.testing.assert_allclose(
            model.scale, 6.10, rtol=2e-1, err_msg="Scale doesn't match R"
        )

    def test_alm_mtcars_dlaplace(self, mtcars_data):
        data = mtcars_data
        """Test ALM with mtcars: mpg ~ wt, dlaplace, likelihood.

        R results:
        - Intercept: 34.33
        - wt: -4.56
        - scale: 2.32
        """
        data = mtcars_data
        y, X = formula("mpg ~ wt", data)

        model = ALM(
            distribution="dlaplace", loss="likelihood", nlopt_kargs={"maxeval": 1000}
        )
        model.fit(X, y)

        np.testing.assert_allclose(
            model.intercept_, 34.33, rtol=1e-1, err_msg="Intercept doesn't match R"
        )
        np.testing.assert_allclose(
            model.coef[0], -4.56, rtol=1e-1, err_msg="wt coefficient doesn't match R"
        )
        np.testing.assert_allclose(
            model.scale, 2.32, rtol=2e-1, err_msg="Scale doesn't match R"
        )

    def test_alm_mtcars_dnorm_mse(self, mtcars_data):
        data = mtcars_data
        """Test ALM with mtcars: mpg ~ wt, dnorm, MSE loss.

        For dnorm, likelihood and MSE are equivalent (Gaussian).
        R results:
        - Intercept: 37.29
        - wt: -5.34
        - scale: 8.70 (sigma^2)
        """
        data = mtcars_data
        y, X = formula("mpg ~ wt", data)

        model = ALM(distribution="dnorm", loss="MSE", nlopt_kargs={"maxeval": 1000})
        model.fit(X, y)

        np.testing.assert_allclose(
            model.intercept_, 37.29, rtol=1e-1, err_msg="Intercept doesn't match R"
        )
        np.testing.assert_allclose(
            model.coef[0], -5.34, rtol=1e-1, err_msg="wt coefficient doesn't match R"
        )

    def test_alm_mtcars_dnorm_mae(self, mtcars_data):
        data = mtcars_data
        """Test ALM with mtcars: mpg ~ wt, dnorm, MAE loss.

        R results (approximate):
        - Intercept: ~35-36
        - wt: ~-4.8 to -5.0
        """
        data = mtcars_data
        y, X = formula("mpg ~ wt", data)

        model = ALM(distribution="dnorm", loss="MAE", nlopt_kargs={"maxeval": 1000})
        model.fit(X, y)

        np.testing.assert_allclose(
            model.intercept_, 35.6, rtol=2e-1, err_msg="Intercept doesn't match R"
        )
        np.testing.assert_allclose(
            model.coef[0], -4.9, rtol=2e-1, err_msg="wt coefficient doesn't match R"
        )

    def test_alm_mtcars_dlogis(self, mtcars_data):
        data = mtcars_data
        """Test ALM with mtcars: mpg ~ wt, dlogis, likelihood.

        R results:
        - Intercept: 36.73
        - wt: -5.26
        - scale: 1.63
        """
        data = mtcars_data
        y, X = formula("mpg ~ wt", data)

        model = ALM(
            distribution="dlogis", loss="likelihood", nlopt_kargs={"maxeval": 1000}
        )
        model.fit(X, y)

        np.testing.assert_allclose(
            model.intercept_, 36.73, rtol=1e-1, err_msg="Intercept doesn't match R"
        )
        np.testing.assert_allclose(
            model.coef[0], -5.26, rtol=1e-1, err_msg="wt coefficient doesn't match R"
        )
        np.testing.assert_allclose(
            model.scale, 1.63, rtol=2e-1, err_msg="Scale doesn't match R"
        )

    def test_alm_mtcars_dt(self, mtcars_data):
        data = mtcars_data
        """Test ALM with mtcars: mpg ~ wt, dt, likelihood.

        R results:
        - Intercept: ~37
        - wt: ~-5.3
        - scale: ~2.9
        """
        data = mtcars_data
        y, X = formula("mpg ~ wt", data)

        model = ALM(
            distribution="dt", loss="likelihood", nu=4, nlopt_kargs={"maxeval": 1000}
        )
        model.fit(X, y)

        np.testing.assert_allclose(
            model.intercept_, 37.0, rtol=1e-1, err_msg="Intercept doesn't match R"
        )
        np.testing.assert_allclose(
            model.coef[0], -5.3, rtol=1e-1, err_msg="wt coefficient doesn't match R"
        )

    def test_alm_mtcars_dgnorm(self, mtcars_data):
        data = mtcars_data
        """Test ALM with mtcars: mpg ~ wt, dgnorm, likelihood.

        R results (shape=2):
        - Intercept: ~37
        - wt: ~-5.3
        - scale: ~2.9
        """
        data = mtcars_data
        y, X = formula("mpg ~ wt", data)

        model = ALM(
            distribution="dgnorm",
            loss="likelihood",
            shape=2.0,
            nlopt_kargs={"maxeval": 1000},
        )
        model.fit(X, y)

        np.testing.assert_allclose(
            model.intercept_, 37.0, rtol=1e-1, err_msg="Intercept doesn't match R"
        )
        np.testing.assert_allclose(
            model.coef[0], -5.3, rtol=1e-1, err_msg="wt coefficient doesn't match R"
        )

    def test_alm_predict_intervals(self, mtcars_data):
        data = mtcars_data
        """Test ALM prediction intervals."""
        np.random.seed(42)
        n = 50
        X = np.column_stack([np.ones(n), np.arange(1, n + 1)])
        y = 2 + 0.5 * np.arange(1, n + 1) + np.random.normal(0, 1, n)

        model = ALM(distribution="dnorm", loss="likelihood")
        model.fit(X, y)

        result = model.predict(X, interval="confidence", level=0.95)

        assert result.mean is not None
        assert result.lower is not None
        assert result.upper is not None
        assert result.mean.shape == y.shape
        assert result.lower.shape == y.shape
        assert result.upper.shape == y.shape

        assert np.all(result.lower <= result.mean)
        assert np.all(result.mean <= result.upper)

        result_no_interval = model.predict(X)
        assert result_no_interval.lower is None
        assert result_no_interval.upper is None

        result_pred = model.predict(X, interval="prediction", level=0.95)
        assert result_pred.lower is not None
        assert result_pred.upper is not None
        assert np.all(result_pred.lower <= result_pred.upper)

        coverage = np.mean((y >= result_pred.lower) & (y <= result_pred.upper))
        assert 0.85 < coverage < 1.0

    def test_predict_result_level_and_variances(self):
        """Test that PredictionResult carries level, variances, side, interval."""
        np.random.seed(42)
        n = 50
        X = np.column_stack([np.ones(n), np.random.normal(0, 1, n)])
        y = X @ [1, 2] + np.random.normal(0, 0.5, n)

        model = ALM(distribution="dnorm")
        model.fit(X, y)

        # With interval: level and variances populated
        result = model.predict(X[:5], interval="prediction", level=0.95)
        assert result.level == 0.95
        assert result.variances is not None
        assert result.variances.shape == (5,)
        assert np.all(result.variances > 0)
        assert result.side == "both"
        assert result.interval == "prediction"

        # Without interval: level stored, variances is None
        result_none = model.predict(X[:5])
        assert result_none.variances is None
        assert result_none.level == 0.95
        assert result_none.side == "both"
        assert result_none.interval == "none"

        # __repr__ returns DataFrame repr
        repr_str = repr(result)
        assert "mean" in repr_str

        # __len__ works
        assert len(result) == 5

        # to_dataframe works
        df = result.to_dataframe()
        assert "mean" in df.columns
        assert "lower" in df.columns
        assert "upper" in df.columns
        assert len(df) == 5

        # DataFrame-like properties
        assert result.shape == (5, 3)
        assert "mean" in result.columns

    def test_predict_result_loglik_and_distribution(self):
        """Test ALM loglik, distribution_, loss_ properties."""
        np.random.seed(42)
        n = 50
        X = np.column_stack([np.ones(n), np.random.normal(0, 1, n)])
        y = X @ [1, 2] + np.random.normal(0, 0.5, n)

        model = ALM(distribution="dnorm")
        model.fit(X, y)

        assert model.loglik is not None
        assert model.loglik == model.log_lik
        assert model.distribution_ == "dnorm"
        assert model.loss_ == "likelihood"

    def test_alm_str_output(self):
        """Test that str(model) produces ADAM-style output."""
        np.random.seed(42)
        n = 50
        X = np.column_stack([np.ones(n), np.random.normal(0, 1, n)])
        y = X @ [1, 2] + np.random.normal(0, 0.5, n)

        model = ALM(distribution="dnorm")
        model.fit(X, y)

        s = str(model)
        assert "Time elapsed:" in s
        assert "Model estimated: ALM(dnorm)" in s
        assert "Distribution assumed in the model: Normal" in s
        assert "Loss function type: likelihood" in s
        assert "Information criteria:" in s
        assert "AIC" in s
        assert "Sample size:" in s

    def test_alm_summary_has_time_elapsed(self):
        """Test that summary() output includes time elapsed."""
        np.random.seed(42)
        n = 50
        X = np.column_stack([np.ones(n), np.random.normal(0, 1, n)])
        y = X @ [1, 2] + np.random.normal(0, 0.5, n)

        model = ALM(distribution="dnorm")
        model.fit(X, y)

        summary = model.summary()
        s = str(summary)
        assert "Time elapsed:" in s
        # Coefficient table still present
        assert "Coefficients:" in s
        assert "(Intercept)" in s

    def test_alm_predict_intervals_side_upper(self, mtcars_data):
        data = mtcars_data
        """Test ALM prediction intervals with side='upper'."""
        data = mtcars_data
        y, X = formula("mpg ~ wt", data)

        model = ALM(
            distribution="dnorm", loss="likelihood", nlopt_kargs={"maxeval": 1000}
        )
        model.fit(X, y)

        result = model.predict(X, interval="confidence", level=0.95, side="upper")

        assert result.lower is None
        assert result.upper is not None
        assert np.all(result.mean <= result.upper)

    def test_alm_predict_intervals_side_lower(self, mtcars_data):
        data = mtcars_data
        """Test ALM prediction intervals with side='lower'."""
        data = mtcars_data
        y, X = formula("mpg ~ wt", data)

        model = ALM(
            distribution="dnorm", loss="likelihood", nlopt_kargs={"maxeval": 1000}
        )
        model.fit(X, y)

        result = model.predict(X, interval="confidence", level=0.95, side="lower")

        assert result.lower is not None
        assert result.upper is None
        assert np.all(result.lower <= result.mean)

    def test_alm_predict_intervals_multiple_levels(self, mtcars_data):
        data = mtcars_data
        """Test ALM prediction intervals with multiple confidence levels."""
        data = mtcars_data
        y, X = formula("mpg ~ wt", data)

        model = ALM(
            distribution="dnorm", loss="likelihood", nlopt_kargs={"maxeval": 1000}
        )
        model.fit(X, y)

        levels = [0.80, 0.90, 0.95]
        result = model.predict(X, interval="confidence", level=levels)

        assert result.lower is not None
        assert result.upper is not None
        assert result.lower.shape[1] == len(levels)
        assert result.upper.shape[1] == len(levels)

    def test_alm_predict_intervals_dlaplace(self, mtcars_data):
        data = mtcars_data
        """Test ALM prediction intervals with dlaplace distribution."""
        data = mtcars_data
        y, X = formula("mpg ~ wt", data)

        model = ALM(
            distribution="dlaplace", loss="likelihood", nlopt_kargs={"maxeval": 1000}
        )
        model.fit(X, y)

        result = model.predict(X, interval="confidence", level=0.95)

        assert result.mean is not None
        assert result.lower is not None
        assert result.upper is not None
        assert np.all(result.lower <= result.mean)
        assert np.all(result.mean <= result.upper)

    def test_alm_predict_intervals_dlogis(self, mtcars_data):
        data = mtcars_data
        """Test ALM prediction intervals with dlogis distribution."""
        data = mtcars_data
        y, X = formula("mpg ~ wt", data)

        model = ALM(
            distribution="dlogis", loss="likelihood", nlopt_kargs={"maxeval": 1000}
        )
        model.fit(X, y)

        result = model.predict(X, interval="prediction", level=0.95)

        assert result.mean is not None
        assert result.lower is not None
        assert result.upper is not None
        assert np.all(result.lower <= result.mean)
        assert np.all(result.mean <= result.upper)

    def test_alm_predict_mean_matches_fitted(self, mtcars_data):
        data = mtcars_data
        """Test that predict mean matches fitted values."""
        data = mtcars_data
        y, X = formula("mpg ~ wt + hp", data)

        model = ALM(
            distribution="dnorm", loss="likelihood", nlopt_kargs={"maxeval": 1000}
        )
        model.fit(X, y)

        result = model.predict(X)
        fitted = model.fitted_values_

        np.testing.assert_allclose(result.mean, fitted, rtol=1e-5)

    def test_alm_predict_intervals_wider_for_prediction(self, mtcars_data):
        data = mtcars_data
        """Test that prediction intervals are wider than confidence intervals."""
        data = mtcars_data
        y, X = formula("mpg ~ wt", data)

        model = ALM(
            distribution="dnorm", loss="likelihood", nlopt_kargs={"maxeval": 1000}
        )
        model.fit(X, y)

        conf_result = model.predict(X, interval="confidence", level=0.95)
        pred_result = model.predict(X, interval="prediction", level=0.95)

        conf_width = np.mean(conf_result.upper - conf_result.lower)
        pred_width = np.mean(pred_result.upper - pred_result.lower)

        assert pred_width > conf_width

    def test_alm_vcov_compare_r(self, mtcars_data):
        data = mtcars_data
        """Test that vcov() matches R exactly."""
        data = mtcars_data
        y, X = formula("mpg ~ wt", data)

        model = ALM(
            distribution="dnorm", loss="likelihood", nlopt_kargs={"maxeval": 1000}
        )
        model.fit(X, y)

        vcov_result = model.vcov()

        r_vcov = np.array([[3.525484, -1.005693], [-1.005693, 0.312594]])

        np.testing.assert_allclose(vcov_result, r_vcov, rtol=1e-5)

    def test_alm_predict_intervals_compare_r_confidence(self, mtcars_data):
        data = mtcars_data
        """Test confidence intervals match R exactly."""
        data = mtcars_data
        y, X = formula("mpg ~ wt", data)

        model = ALM(
            distribution="dnorm", loss="likelihood", nlopt_kargs={"maxeval": 1000}
        )
        model.fit(X, y)

        result = model.predict(X, interval="confidence", level=0.95)

        r_mean = np.array(
            [
                23.282611,
                21.919770,
                24.885952,
                20.102650,
                18.900144,
                18.793255,
                18.205363,
                20.236262,
                20.450041,
                18.900144,
                18.900144,
                15.533127,
                17.350247,
                17.083024,
                9.226650,
                8.296712,
                8.718926,
                25.527289,
                28.653805,
                27.478021,
                24.111004,
                18.472586,
                18.926866,
                16.762355,
                16.735633,
                26.943574,
                25.847957,
                29.198941,
                20.343151,
                22.480940,
                18.205363,
                22.427495,
            ]
        )

        r_lower = np.array(
            [
                21.988668,
                20.752751,
                23.383008,
                19.003004,
                17.771469,
                17.659216,
                17.034274,
                19.136179,
                19.347720,
                17.771469,
                17.771469,
                14.064349,
                16.104455,
                15.809403,
                6.658271,
                5.547468,
                6.052112,
                23.927797,
                26.519252,
                25.554415,
                22.715653,
                17.319886,
                17.799465,
                15.452833,
                15.423002,
                25.112491,
                24.198041,
                26.963760,
                19.242185,
                21.268498,
                17.034274,
                21.219818,
            ]
        )

        r_upper = np.array(
            [
                24.576553,
                23.086790,
                26.388897,
                21.202296,
                20.028818,
                19.927293,
                19.376452,
                21.336345,
                21.552362,
                20.028818,
                20.028818,
                17.001905,
                18.596039,
                18.356644,
                11.795030,
                11.045957,
                11.385739,
                27.126781,
                30.788357,
                29.401626,
                25.506355,
                19.625286,
                20.054268,
                18.071877,
                18.048264,
                28.774656,
                27.497873,
                31.434122,
                21.444117,
                23.693382,
                19.376452,
                23.635172,
            ]
        )

        np.testing.assert_allclose(result.mean, r_mean, rtol=1e-5)
        np.testing.assert_allclose(result.lower, r_lower, rtol=1e-5)
        np.testing.assert_allclose(result.upper, r_upper, rtol=1e-5)

    def test_alm_predict_intervals_compare_r_prediction(self, mtcars_data):
        data = mtcars_data
        """Test prediction intervals match R exactly."""
        data = mtcars_data
        y, X = formula("mpg ~ wt", data)

        model = ALM(
            distribution="dnorm", loss="likelihood", nlopt_kargs={"maxeval": 1000}
        )
        model.fit(X, y)

        result = model.predict(X, interval="prediction", level=0.95)

        r_lower = np.array(
            [
                16.928937,
                15.590725,
                18.486442,
                13.785680,
                12.578057,
                12.470207,
                11.875565,
                13.919216,
                14.132605,
                12.578057,
                12.578057,
                9.141555,
                11.006204,
                10.733457,
                2.496758,
                1.495740,
                1.950855,
                19.104419,
                22.077240,
                20.966866,
                17.735905,
                12.146165,
                12.605006,
                10.405490,
                10.378127,
                20.459150,
                19.412345,
                22.589030,
                14.025952,
                16.143362,
                11.875565,
                16.090827,
            ]
        )

        r_upper = np.array(
            [
                29.636284,
                28.248816,
                31.285462,
                26.419620,
                25.222231,
                25.116302,
                24.535160,
                26.553308,
                26.767477,
                25.222231,
                25.222231,
                21.924699,
                23.694290,
                23.432590,
                15.956543,
                15.097685,
                15.486996,
                31.950159,
                35.230369,
                33.989176,
                30.486103,
                24.799007,
                25.248727,
                23.119220,
                23.093139,
                33.427997,
                32.283569,
                35.808851,
                26.660351,
                28.818518,
                24.535160,
                28.764164,
            ]
        )

        np.testing.assert_allclose(result.lower, r_lower, rtol=1e-5)
        np.testing.assert_allclose(result.upper, r_upper, rtol=1e-5)

    def test_alm_predict_intervals_compare_r_multiple_levels(self, mtcars_data):
        data = mtcars_data
        """Test multiple confidence levels match R exactly."""
        data = mtcars_data
        y, X = formula("mpg ~ wt", data)

        model = ALM(
            distribution="dnorm", loss="likelihood", nlopt_kargs={"maxeval": 1000}
        )
        model.fit(X, y)

        levels = [0.80, 0.90, 0.95]
        result = model.predict(X, interval="confidence", level=levels)

        r_lower_80 = np.array(
            [
                22.452358,
                21.170957,
                23.921595,
                19.397067,
                18.175935,
                18.065603,
                17.453939,
                19.530398,
                19.742741,
                18.175935,
                18.175935,
                14.590692,
                16.550890,
                16.265811,
                7.578661,
                6.532672,
                7.007777,
                24.500982,
                27.284179,
                26.243748,
                23.215683,
                17.732961,
                18.203474,
                15.922106,
                15.893389,
                25.768668,
                24.789296,
                27.764747,
                19.636721,
                21.702982,
                17.453939,
                21.652595,
            ]
        )

        r_lower_90 = np.array(
            [
                22.207260,
                20.949901,
                23.636908,
                19.188773,
                17.962142,
                17.850795,
                17.232112,
                19.322021,
                19.533940,
                17.962142,
                17.962142,
                14.312477,
                16.314913,
                16.024562,
                7.092160,
                6.011912,
                6.502631,
                24.198007,
                26.879853,
                25.879380,
                22.951377,
                17.514618,
                17.989922,
                15.674058,
                15.644751,
                25.421825,
                24.476770,
                27.341360,
                19.428177,
                21.473322,
                17.232112,
                21.423837,
            ]
        )

        r_lower_95 = np.array(
            [
                21.988668,
                20.752751,
                23.383008,
                19.003004,
                17.771469,
                17.659216,
                17.034274,
                19.136179,
                19.347720,
                17.771469,
                17.771469,
                14.064349,
                16.104455,
                15.809403,
                6.658271,
                5.547468,
                6.052112,
                23.927797,
                26.519252,
                25.554415,
                22.715653,
                17.319886,
                17.799465,
                15.452833,
                15.423002,
                25.112491,
                24.198041,
                26.963760,
                19.242185,
                21.268498,
                17.034274,
                21.219818,
            ]
        )

        np.testing.assert_allclose(result.lower[:, 0], r_lower_80, rtol=1e-5)
        np.testing.assert_allclose(result.lower[:, 1], r_lower_90, rtol=1e-5)
        np.testing.assert_allclose(result.lower[:, 2], r_lower_95, rtol=1e-5)

    def test_alm_predict_intervals_compare_r_side_upper(self, mtcars_data):
        data = mtcars_data
        """Test side='upper' matches R exactly."""
        data = mtcars_data
        y, X = formula("mpg ~ wt", data)

        model = ALM(
            distribution="dnorm", loss="likelihood", nlopt_kargs={"maxeval": 1000}
        )
        model.fit(X, y)

        result = model.predict(X, interval="confidence", level=0.95, side="upper")

        r_upper = np.array(
            [
                24.357961,
                22.889639,
                26.134996,
                21.016527,
                19.838146,
                19.735714,
                19.178613,
                21.150502,
                21.366141,
                19.838146,
                19.838146,
                16.753777,
                18.385581,
                18.141485,
                11.361140,
                10.581513,
                10.935221,
                26.856570,
                30.427756,
                29.076662,
                25.270631,
                19.430555,
                19.863810,
                17.850653,
                17.826514,
                28.465322,
                27.219144,
                31.056521,
                21.258125,
                23.488558,
                19.178613,
                23.431153,
            ]
        )

        assert result.lower is None
        np.testing.assert_allclose(result.upper, r_upper, rtol=1e-5)

    def test_alm_predict_intervals_compare_r_side_lower(self, mtcars_data):
        data = mtcars_data
        """Test side='lower' matches R exactly."""
        data = mtcars_data
        y, X = formula("mpg ~ wt", data)

        model = ALM(
            distribution="dnorm", loss="likelihood", nlopt_kargs={"maxeval": 1000}
        )
        model.fit(X, y)

        result = model.predict(X, interval="confidence", level=0.95, side="lower")

        r_lower = np.array(
            [
                22.207260,
                20.949901,
                23.636908,
                19.188773,
                17.962142,
                17.850795,
                17.232112,
                19.322021,
                19.533940,
                17.962142,
                17.962142,
                14.312477,
                16.314913,
                16.024562,
                7.092160,
                6.011912,
                6.502631,
                24.198007,
                26.879853,
                25.879380,
                22.951377,
                17.514618,
                17.989922,
                15.674058,
                15.644751,
                25.421825,
                24.476770,
                27.341360,
                19.428177,
                21.473322,
                17.232112,
                21.423837,
            ]
        )

        np.testing.assert_allclose(result.lower, r_lower, rtol=1e-5)
        assert result.upper is None


class TestALMOrders:
    """Tests for ALM with ARIMA orders parameter.

    These tests compare Python ALM with R alm() function using ARIMA orders.

    Note: The orders parameter implements AR(p) terms. The d (differencing)
    parameter works differently between R and Python - R uses a polynomial
    formulation while Python uses a simpler lag-based approach.
    """

    @pytest.fixture
    def mtcars_data(self, mtcars):
        """Load mtcars data."""
        return mtcars.to_dict(orient="list")

    def test_alm_mtcars_orders_p1_d0(self, mtcars_data):
        """Test ALM with mtcars: mpg ~ wt, orders=(1,0,0), dnorm.

        R results (alm with orders=c(1,0,0)):
        - Intercept: 41.17
        - wt: -5.82
        - mpgLag1: -0.118
        - scale: 8.42 (sigma^2)
        - log-likelihood: -79.49
        """
        data = mtcars_data
        y, X = formula("mpg ~ wt", data)

        model = ALM(
            distribution="dnorm",
            loss="likelihood",
            orders=(1, 0, 0),
            nlopt_kargs={"maxeval": 5000},
        )
        model.fit(X, y)

        np.testing.assert_allclose(
            model.intercept_, 41.17, rtol=5e-2, err_msg="Intercept doesn't match R"
        )
        np.testing.assert_allclose(
            model.coef[0], -5.82, rtol=5e-2, err_msg="wt coefficient doesn't match R"
        )
        np.testing.assert_allclose(
            model.coef[1],
            -0.118,
            rtol=1e-1,
            err_msg="mpgLag1 coefficient doesn't match R",
        )
        np.testing.assert_allclose(
            model.scale, 8.42, rtol=5e-2, err_msg="Scale doesn't match R"
        )
        np.testing.assert_allclose(
            model.log_lik, -79.49, rtol=5e-2, err_msg="Log-likelihood doesn't match R"
        )

    def test_alm_mtcars_orders_p2_d0(self, mtcars_data):
        """Test ALM with mtcars: mpg ~ wt, orders=(2,0,0), dnorm.

        R results (alm with orders=c(2,0,0)):
        - Intercept: 42.78
        - wt: -5.78
        - mpgLag1: -0.023
        - mpgLag2: -0.181
        - scale: 7.59 (sigma^2)
        - log-likelihood: -77.83
        """
        data = mtcars_data
        y, X = formula("mpg ~ wt", data)

        model = ALM(
            distribution="dnorm",
            loss="likelihood",
            orders=(2, 0, 0),
            nlopt_kargs={"maxeval": 5000},
        )
        model.fit(X, y)

        np.testing.assert_allclose(
            model.intercept_, 42.78, rtol=5e-2, err_msg="Intercept doesn't match R"
        )
        np.testing.assert_allclose(
            model.coef[0], -5.78, rtol=5e-2, err_msg="wt coefficient doesn't match R"
        )
        np.testing.assert_allclose(
            model.coef[1], -0.023, rtol=1, err_msg="mpgLag1 coefficient doesn't match R"
        )
        np.testing.assert_allclose(
            model.coef[2],
            -0.181,
            rtol=1e-1,
            err_msg="mpgLag2 coefficient doesn't match R",
        )
        np.testing.assert_allclose(
            model.scale, 7.59, rtol=5e-2, err_msg="Scale doesn't match R"
        )
        np.testing.assert_allclose(
            model.log_lik, -77.83, rtol=5e-2, err_msg="Log-likelihood doesn't match R"
        )

    def test_alm_orders_ma_not_implemented(self, mtcars_data):
        """Test that MA(q) raises NotImplementedError."""
        data = mtcars_data
        y, X = formula("mpg ~ wt", data)

        model = ALM(
            distribution="dnorm",
            loss="likelihood",
            orders=(0, 0, 1),
            nlopt_kargs={"maxeval": 100},
        )

        with pytest.raises(NotImplementedError, match="MA.*not implemented"):
            model.fit(X, y)

    def test_alm_orders_feature_names(self):
        """Test that orders parameter adds correct feature names."""
        data = {
            "y": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
            "x": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        }
        y, X = formula("y ~ x", data)

        model = ALM(distribution="dnorm", orders=(2, 0, 0))
        model.fit(X, y)

        assert "yLag1" in model._feature_names
        assert "yLag2" in model._feature_names

    def test_alm_orders_i1_pure_i(self, mtcars_data):
        """Test ALM with pure I(1) differencing: orders=(0,1,0).

        For a pure I(1) model (random walk with drift), the ARI polynomial
        is (1-B), giving a single constrained lag coefficient of 1.0.
        """
        data = mtcars_data
        y, X = formula("mpg ~ wt", data)

        model = ALM(
            distribution="dnorm",
            loss="likelihood",
            orders=(0, 1, 0),
            nlopt_kargs={"maxeval": 2000},
        )
        model.fit(X, y)

        assert model.arima_string_ == "ARIMA(0,1,0)"
        assert model.arima_polynomial_ is not None
        assert list(model.arima_polynomial_.keys()) == ["mpgLag1"]
        np.testing.assert_allclose(
            model.arima_polynomial_["mpgLag1"],
            1.0,
            atol=1e-10,
            err_msg="Pure I(1) lag coefficient must be exactly 1.0",
        )

    def test_alm_orders_ari11(self, mtcars_data):
        """Test ALM with ARI(1,1): orders=(1,1,0).

        For ARI(1,1), the combined polynomial of AR(1)*(1-B) gives
        coefficients [1+phi1, -phi1] for [Lag1, Lag2], which always sum to 1.
        """
        data = mtcars_data
        y, X = formula("mpg ~ wt", data)

        model = ALM(
            distribution="dnorm",
            loss="likelihood",
            orders=(1, 1, 0),
            nlopt_kargs={"maxeval": 5000},
        )
        model.fit(X, y)

        assert model.arima_string_ == "ARIMA(1,1,0)"
        assert model.arima_polynomial_ is not None
        assert list(model.arima_polynomial_.keys()) == ["mpgLag1", "mpgLag2"]

        # Invariant: coefficients of ARI(1,d) polynomial always sum to 1
        poly_sum = sum(model.arima_polynomial_.values())
        np.testing.assert_allclose(
            poly_sum,
            1.0,
            atol=1e-8,
            err_msg="ARI(1,1) polynomial coefficients must sum to 1.0",
        )

    def test_alm_orders_ari11_feature_names(self, mtcars_data):
        """Test feature names and arima_polynomial_ keys for ARI(1,1).

        For orders=(1,1,0): ar_order=1 free phi parameter → 1 lag name in
        _feature_names; all ari_order=2 lag names in arima_polynomial_.
        """
        data = mtcars_data
        y, X = formula("mpg ~ wt", data)

        model = ALM(
            distribution="dnorm", orders=(1, 1, 0), nlopt_kargs={"maxeval": 2000}
        )
        model.fit(X, y)

        # Only the ar_order=1 free phi params appear in _feature_names
        assert "mpgLag1" in model._feature_names
        assert "mpgLag2" not in model._feature_names

        # arima_polynomial_ covers all ari_order=2 lags
        assert list(model.arima_polynomial_.keys()) == ["mpgLag1", "mpgLag2"]


_RNG = np.random.default_rng(7)
_X1 = _RNG.normal(size=150)
_Z = 1 + 0.4 * _X1 + _RNG.normal(0, 0.5, 150)
_COUNTS = _RNG.poisson(np.exp(_Z)).astype(float)
_POINT_LIK_DATA = {
    "dnorm": _Z,
    "dlaplace": _Z,
    "ds": _Z,
    "dgnorm": _Z,
    "dlogis": _Z,
    "dt": _Z,
    "dalaplace": _Z,
    "dlnorm": np.exp(_Z),
    "dllaplace": np.exp(_Z),
    "dls": np.exp(_Z),
    "dlgnorm": np.exp(_Z),
    "dinvgauss": np.exp(_Z),
    "dgamma": np.exp(_Z),
    "dexp": np.exp(_Z),
    "dbcnorm": np.exp(_Z),
    "dchisq": np.exp(_Z),
    "dlogitnorm": 1 / (1 + np.exp(-(_Z - 1))),
    "dbeta": 1 / (1 + np.exp(-(_Z - 1))),
    "dfnorm": np.abs(_Z - 1),
    "drectnorm": np.maximum(_Z - 1, 0) + 1e-9,
    "dpois": _COUNTS,
    "dnbinom": _COUNTS,
    "dgeom": _COUNTS,
}
_POINT_LIK_KWARGS = {
    "dbcnorm": {"lambda_bc": 0.1},
    "dalaplace": {"alpha": 0.3},
    "dgnorm": {"shape": 1.5},
    "dlgnorm": {"shape": 1.5},
}


@pytest.mark.parametrize("distribution", sorted(_POINT_LIK_DATA))
def test_point_lik_sums_to_loglik(distribution):
    """The point likelihoods add up to the log-likelihood, as in R's pointLik."""
    X = np.column_stack([np.ones(150), _X1])
    model = ALM(distribution=distribution, **_POINT_LIK_KWARGS.get(distribution, {}))
    model.fit(X, _POINT_LIK_DATA[distribution])
    assert np.sum(point_lik(model)) == pytest.approx(model.loglik, rel=1e-8)


_Y_OCC = (_RNG.random(150) < 0.6) * np.exp(_Z)


@pytest.mark.parametrize(
    "distribution", ["dnorm", "dlnorm", "dgamma", "dlaplace", "dinvgauss"]
)
def test_occurrence_likelihood_matches_point_lik(distribution):
    """With an occurrence model the scale is estimated on the non-zeroes, as in R."""
    X = np.column_stack([np.ones(150), _X1])
    occurrence = ALM(distribution="plogis").fit(X, (_Y_OCC != 0).astype(float))
    model = ALM(distribution=distribution, occurrence=occurrence).fit(X, _Y_OCC)
    assert np.isfinite(model.loglik)
    assert np.sum(point_lik(model)) == pytest.approx(model.loglik, rel=1e-8)


def test_role_estimates_like_the_likelihood():
    """ROLE maximises the trimmed likelihood (trim=0.05 by default, as in R)."""
    X = np.column_stack([np.ones(150), _X1])
    role = ALM(distribution="dnorm", loss="ROLE").fit(X, _Z)
    lik = ALM(distribution="dnorm").fit(X, _Z)
    assert np.isfinite(role.loglik)
    assert np.allclose(
        np.r_[role.intercept_, role.coef], np.r_[lik.intercept_, lik.coef], atol=0.2
    )


def test_sigma_uses_nparam():
    """sigma() divides by n - nparam, counting the estimated extra parameters but not
    the scale, as R."""
    X = np.column_stack([np.ones(150), _X1])
    model = ALM(distribution="dgnorm").fit(X, _Z)
    residuals = np.asarray(model.residuals_, dtype=float)
    expected = np.sqrt(np.sum(residuals**2) / (len(residuals) - model.nparam + 1))
    assert model.sigma == pytest.approx(expected)


def test_dbinom_size_is_the_number_of_values_less_one():
    """As R's alm(), the size of dbinom is the number of distinct values less one."""
    X = np.ones((150, 1))
    model = ALM(distribution="dbinom").fit(X, _COUNTS)
    assert model.size_ == len(np.unique(_COUNTS)) - 1
    assert model.scale == model.size_


def test_qalaplace_vectorised_over_location():
    from greybox.distributions import qalaplace

    q = qalaplace(0.9, mu=np.array([0.0, 1.0, 2.0]), scale=1.0, alpha=0.3)
    assert np.allclose(np.diff(q), 1.0)


def test_dbcnorm_predicts_with_the_estimated_lambda():
    X = np.column_stack([np.ones(150), _X1])
    model = ALM(distribution="dbcnorm").fit(X, np.exp(_Z))
    prediction = model.predict(X[:3], interval="prediction")
    assert np.all(np.isfinite(np.asarray(prediction.upper)))


# ---------------------------------------------------------------------------
# Latent sizes of the dynamic models with an occurrence model
# ---------------------------------------------------------------------------

_N_AR = 200
_X_AR = _RNG.normal(size=_N_AR)
_Z_AR = np.zeros(_N_AR)
for _t in range(_N_AR):
    _Z_AR[_t] = 15 + 0.4 * _X_AR[_t] + 0.7 * (_Z_AR[_t - 1] if _t > 0 else 50)
    _Z_AR[_t] += _RNG.normal(0, 1)
_Y_AR = (_RNG.random(_N_AR) < 0.6) * _Z_AR
_XM_AR = np.column_stack([np.ones(_N_AR), _X_AR])


def _alm_latent(c, a, z, observed, initial_mean):
    from greybox._native_alm_latent import alm_latent

    return alm_latent(
        np.asarray(c, float),
        np.asarray(a, float),
        np.asarray(z, float),
        np.asarray(observed, np.int32),
        np.asarray(initial_mean, float),
        np.zeros(0),
        True,
    )


def test_alm_latent_ar1_variances():
    """After an observed value, the variances of AR(1) grow as 1 + a^2 + a^4..."""
    a = 0.7
    result = _alm_latent(np.zeros(5), [a], [1, 0, 0, 0, 0], [1, 0, 0, 0, 0], [0.0])
    expected = [1, 1, 1 + a**2, 1 + a**2 + a**4, 1 + a**2 + a**4 + a**6]
    assert np.allclose(result["variance"], expected)
    assert np.allclose(result["mu"], [0, a, a**2, a**3, a**4])


def test_alm_latent_is_the_gaussian_conditional():
    """The filter gives the mean and variance of z_t given the observed values before it."""
    rng = np.random.default_rng(3)
    a, n = np.array([0.5, 0.3]), 8
    c, z, m0 = rng.normal(size=n), rng.normal(size=n), np.array([1.0, -1.0])
    observed = np.array([1, 0, 0, 1, 0, 1, 0, 0])
    # z = L^{-1}(b + e), with the presample in b
    L = np.eye(n) - a[0] * np.eye(n, k=-1) - a[1] * np.eye(n, k=-2)
    b = c.copy()
    b[0] += a @ m0
    b[1] += a[1] * m0[0]
    mean = np.linalg.solve(L, b)
    covariance = np.linalg.solve(L, np.linalg.inv(L).T)
    result = _alm_latent(c, a, z, observed, m0)
    for t in range(n):
        o = np.flatnonzero(observed[:t])
        gain = (
            np.linalg.solve(covariance[np.ix_(o, o)], covariance[o, t])
            if len(o)
            else []
        )
        assert result["mu"][t] == pytest.approx(mean[t] + np.dot(gain, z[o] - mean[o]))
        assert result["variance"][t] == pytest.approx(
            covariance[t, t] - np.dot(gain, covariance[o, t])
        )


@pytest.mark.parametrize("distribution", ["dnorm", "dlnorm", "dgamma", "dlaplace"])
@pytest.mark.parametrize("ar_order", [1, 2])
def test_occurrence_ari_likelihood_matches_point_lik(distribution, ar_order):
    """The zeros give only the occurrence likelihood, with no entropy of the sizes."""
    occurrence = ALM(distribution="plogis").fit(_XM_AR, (_Y_AR != 0).astype(float))
    model = ALM(
        distribution=distribution, occurrence=occurrence, orders=(ar_order, 0, 0)
    )
    model.fit(_XM_AR, _Y_AR)
    assert np.isfinite(model.loglik)
    assert np.sum(point_lik(model)) == pytest.approx(model.loglik, rel=1e-8)
    # The lags at the zeros are the latent sizes, near the observed ones, not zeros
    lags = model._X_train_[1:, -ar_order]
    assert np.all(lags[_Y_AR[:-1] == 0] > 0.8 * np.min(lags[_Y_AR[:-1] != 0]))


def test_ari_zeros_are_kept_without_occurrence():
    """Without an occurrence model the zeros are observed values of the response."""
    model = ALM(distribution="dnorm", orders=(1, 0, 0)).fit(_XM_AR, _Y_AR)
    assert np.array_equal(model._X_train_[1:, -1], _Y_AR[:-1])


def test_ari_prediction_intervals_widen():
    """The prediction variance of AR(1) grows with the horizon."""
    model = ALM(distribution="dnorm", orders=(1, 0, 0)).fit(_XM_AR, _Z_AR)
    prediction = model.predict(np.ones((6, 2)), interval="prediction")
    width = np.ravel(prediction.upper) - np.ravel(prediction.lower)
    assert np.all(np.diff(width) > 0)


def test_ari_forecast_after_zeros_uses_the_latent_sizes():
    """After trailing zeros the forecast goes on from the latent sizes, not from zero."""
    y = _Y_AR.copy()
    y[-3:] = 0
    occurrence = ALM(distribution="plogis").fit(_XM_AR, (y != 0).astype(float))
    model = ALM(distribution="dnorm", occurrence=occurrence, orders=(1, 0, 0))
    model.fit(_XM_AR, y)
    prediction = model.predict(
        np.ones((2, 2)), interval="prediction", occurrence=np.ones(2)
    )
    assert np.all(np.ravel(prediction.mean) > 40)
    # The first step is three steps after the last observed size
    width = np.ravel(prediction.upper) - np.ravel(prediction.lower)
    assert width[0] > 2 * 1.96 * model.sigma * 1.2


def test_laplace_vcov_is_the_expected_information():
    """The non-smooth Laplace likelihood takes the expected information, s^2 (X'X)^-1."""
    X = np.column_stack([np.ones(150), _X1])
    model = ALM(distribution="dlaplace").fit(X, _Z)
    assert np.allclose(model.vcov(), model.scale**2 * np.linalg.inv(X.T @ X), rtol=1e-6)


class TestALMResidualDiagnostics:
    """hatvalues(), rstandard() and rstudent(), as R's methods for alm."""

    @pytest.fixture(scope="class")
    def data(self):
        rng = np.random.default_rng(3)
        x = rng.normal(size=(50, 2))
        X = np.column_stack([np.ones(50), x])
        return X, 5 + x @ np.array([1.0, -2.0]) + rng.normal(size=50)

    def test_hatvalues_normal(self, data):
        X, y = data
        hat = ALM().fit(X, y).hatvalues()
        assert np.isclose(hat.sum(), 3)
        assert np.allclose(hat, np.diag(X @ np.linalg.inv(X.T @ X) @ X.T))

    def test_rstandard_rstudent_normal(self, data):
        """The classical standardised and studentised residuals of the regression."""
        X, y = data
        model = ALM().fit(X, y)
        hat = model.hatvalues()
        errors = model.residuals - model.residuals.mean()
        n, k = 50, model.nparam
        standardised = model.residuals / np.sqrt(model.scale * (1 - hat))
        assert np.allclose(model.rstandard(), standardised)
        others = (np.sum(errors**2) - errors**2) / (n - k - 1)
        assert np.allclose(model.rstudent(), errors / np.sqrt(others * (1 - hat)))

    def test_occurrence_zeros_are_nan(self, data):
        X, y = data
        rng = np.random.default_rng(4)
        sizes = np.exp(y / 5) * (rng.random(50) < 0.7)
        model = ALM(distribution="dlnorm", occurrence="plogis").fit(X, sizes)
        for residuals in (model.rstandard(), model.rstudent()):
            assert np.all(np.isnan(residuals[sizes == 0]))
            assert np.all(np.isfinite(residuals[sizes != 0]))

    @pytest.mark.parametrize(
        "distribution", ["dlaplace", "ds", "dgnorm", "dalaplace", "dlogis", "dgamma"]
    )
    def test_other_distributions(self, data, distribution):
        X, y = data
        model = ALM(distribution=distribution).fit(X, y + 10)
        for method in ("hatvalues", "rstandard", "rstudent"):
            assert np.all(np.isfinite(getattr(model, method)()))


class TestScaleModel:
    """The scale model of ALM: ALM(scale_formula=...), sm() and implant()."""

    @pytest.fixture
    def data(self):
        import pandas as pd

        rng = np.random.default_rng(41)
        x1, x2 = rng.normal(10, 3, 100), rng.normal(50, 5, 100)
        y = 100 + 0.5 * x1 - 0.75 * x2 + np.exp(0.4 + 0.1 * x1) * rng.normal(size=100)
        return pd.DataFrame({"y": y, "x1": x1, "x2": x2})

    def test_formula_design_and_model_agree(self, data):
        from greybox import ScaleModel, implant, sm

        y, X = formula("y ~ x1 + x2", data)
        by_formula = ALM(scale_formula="~ x1").fit(X, y)
        by_design = ALM(scale_formula=formula("~ x1", data, return_type="X")).fit(X, y)
        location = ALM().fit(X, y)
        scale = sm(location, "~ x1")
        by_model = ALM(scale_formula=scale).fit(X, y)
        implanted = implant(location, scale)
        assert isinstance(by_formula.scale_model, ScaleModel)
        assert location.scale_model is None
        for model in (by_design, by_model, implanted):
            np.testing.assert_allclose(
                model.scale_model.coefficients, by_formula.scale_model.coefficients
            )
            assert model.nparam == by_formula.nparam == 3 + 2
            np.testing.assert_allclose(model.loglik, by_formula.loglik)
            np.testing.assert_allclose(model.aicc, by_formula.aicc)
        # The likelihood is that of the scale model, which is the maximum
        assert by_formula.loglik == by_formula.scale_model.loglik
        assert by_formula.loglik > location.loglik
        np.testing.assert_allclose(np.sum(point_lik(by_formula)), by_formula.loglik)

    def test_extract_scale_and_sigma(self, data):
        y, X = formula("y ~ x1 + x2", data)
        model = ALM(distribution="dlaplace", scale_formula="~ x1").fit(X, y)
        np.testing.assert_allclose(model.extract_scale(), model.scale_model.fitted)
        np.testing.assert_allclose(
            model.extract_sigma(), np.sqrt(2) * model.extract_scale()
        )
        assert model.scale_model.extract_scale() == 1.0
        constant = ALM(distribution="dlaplace").fit(X, y)
        assert constant.extract_scale() == constant.scale
        assert constant.extract_sigma() == constant.sigma

    def test_predict_new_data(self, data):
        y, X = formula("y ~ x1 + x2", data.iloc[:90])
        new = formula("y ~ x1 + x2", data.iloc[90:], return_type="X")
        model = ALM(scale_formula="~ x1").fit(X, y)
        prediction = model.predict(new, interval="prediction")
        # The same with the design matrix of the location model, as the regressors of
        # the scale are among them
        np.testing.assert_allclose(
            model.predict(new.to_numpy(), interval="prediction").lower,
            prediction.lower,
        )
        scale = model.scale_model.predict(new).mean
        np.testing.assert_allclose(
            prediction.scale**2 - model._calculate_variance(new.to_numpy()), scale
        )
        # The regressors of the scale outside of the location model need a DataFrame
        outside = ALM(scale_formula=formula("~ x2", data.iloc[:90], return_type="X"))
        outside.fit(formula("y ~ x1", data.iloc[:90], return_type="X"), y)
        outside.predict(new, interval="prediction")
        with pytest.raises(ValueError, match="scale model needs the regressors"):
            outside.predict(
                new[["(Intercept)", "x1"]].to_numpy(), interval="prediction"
            )

    def test_summary_and_checks(self, data):
        from greybox import implant, sm

        y, X = formula("y ~ x1 + x2", data)
        with pytest.warns(UserWarning, match="Switching to likelihood"):
            model = ALM(loss="MSE", scale_formula="~ x1").fit(X, y)
        assert model.loss == "likelihood"
        summary = model.summary()
        assert list(summary.scale_parameters) == [False] * 3 + [True] * 2
        assert "Coefficients for scale:" in str(summary)
        assert model.confint().shape == (5, 2)
        text = str(model.scale_model.summary())
        assert text.startswith("Scale model for the variable: y")
        assert "Error standard deviation" not in text
        assert "Formula: ~ x1" in str(model.scale_model)
        assert np.all(np.isfinite(model.scale_model.vcov()))
        with pytest.raises(TypeError):
            model.scale_model.fit(X, y)
        with pytest.raises(TypeError):
            implant(model, model)
        with pytest.raises(ValueError, match="does not support"):
            sm(ALM(distribution="dpois").fit(X, np.round(np.abs(y))), "~ x1")
        with pytest.raises(ValueError, match="names of the regressors"):
            ALM(scale_formula="~ x1").fit(X.to_numpy(), y)
        # The names of the regressors may come with feature_names
        named = ALM(scale_formula="~ x1").fit(
            X.to_numpy(), y, feature_names=["x1", "x2"]
        )
        np.testing.assert_allclose(
            named.scale_model.coefficients, model.scale_model.coefficients
        )


def test_provided_parameters():
    """The model evaluated at the provided parameters, as R's alm(parameters=): the
    estimates of a fitted model give back its fit, the shape first when not given."""
    rng = np.random.default_rng(41)
    X = np.column_stack([np.ones(50), rng.normal(size=(50, 2))])
    y = X @ np.array([5.0, 2.0, -1.0]) + rng.normal(size=50)
    for kwargs in ({"distribution": "dnorm"}, {"distribution": "dgnorm"}):
        fitted = ALM(**kwargs).fit(X, y)
        provided = ALM(**kwargs, parameters=fitted.B_).fit(X, y)
        assert np.allclose(provided.coef, fitted.coef)
        assert np.isclose(provided.loglik, fitted.loglik)
        assert provided.nparam == fitted.nparam
        assert np.allclose(provided.fitted, fitted.fitted)
    with pytest.raises(ValueError, match="parameters"):
        ALM(parameters=[1.0, 2.0]).fit(X, y)
    with pytest.raises(ValueError, match="LASSO"):
        ALM(loss="LASSO", lambda_l1=0.1, parameters=[5.0, 2.0, -1.0]).fit(X, y)
