Below is a complete pytest + Selenium test implementation for the End-to-end Ride Booking flow you described. It includes:

- Chrome WebDriver (using webdriver-manager)
- Configurable base URL, credentials, and headless mode (via pytest CLI options)
- Fixtures for setup/teardown
- Explicit waits (WebDriverWait + expected_conditions)
- Error handling and screenshots on failure
- Placeholder selectors and clear comments where you must replace selectors with those for your application
- Optional cancellation flow controlled by a config flag
- Assertions at each verification step

Pip install instructions
- pip install selenium webdriver-manager pytest

Note: You must have Chrome installed that matches the chromedriver version webdriver-manager downloads.

Files
1) conftest.py — pytest fixtures and CLI options
2) tests/test_ride_booking.py — the test itself

conftest.py
```
import os
import pytest
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from webdriver_manager.chrome import ChromeDriverManager

def pytest_addoption(parser):
    parser.addoption("--base-url", action="store", default="https://example-rides-app.test",
                     help="Base URL of the application under test. Replace with real URL.")
    parser.addoption("--username", action="store", default="testuser@example.com",
                     help="Test username - replace with real credential or pass on CLI")
    parser.addoption("--password", action="store", default="Password123!",
                     help="Test password - replace with real credential or pass on CLI")
    parser.addoption("--headless", action="store_true", default=False,
                     help="Run Chrome in headless mode")

@pytest.fixture(scope="session")
def config(request):
    """
    Central configuration dict. Can be extended to load from file/env.
    """
    return {
        "base_url": request.config.getoption("--base-url"),
        "username": request.config.getoption("--username"),
        "password": request.config.getoption("--password"),
        # Toggle whether we cancel after booking in the test:
        "cancel_after_booking": False,  # Set to True to exercise cancellation flow
        "headless": request.config.getoption("--headless"),
        # Screenshot directory
        "screenshot_dir": os.path.join(os.getcwd(), "screenshots"),
    }

@pytest.fixture(scope="function")
def driver(config, request):
    """
    Create and yield a Chrome WebDriver instance. Quits on teardown.
    """
    chrome_options = webdriver.ChromeOptions()
    # Example options; add more as needed
    chrome_options.add_argument("--no-sandbox")
    chrome_options.add_argument("--disable-dev-shm-usage")
    if config.get("headless"):
        chrome_options.add_argument("--headless=new")  # or --headless for older versions
        chrome_options.add_argument("--window-size=1920,1080")

    # Initialize Chrome via webdriver-manager
    service = Service(ChromeDriverManager().install())
    driver = webdriver.Chrome(service=service, options=chrome_options)

    # implicit wait can be small; we rely mainly on explicit waits
    driver.implicitly_wait(2)

    # ensure screenshot directory exists
    os.makedirs(config["screenshot_dir"], exist_ok=True)

    yield driver

    # Teardown
    try:
        driver.quit()
    except Exception:
        pass
```

tests/test_ride_booking.py
```
import os
import time
import traceback
from datetime import datetime

import pytest
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC

# -----------------------------------------------------------------------------
# IMPORTANT: Replace the example selectors below with the real selectors for
# your application (IDs, XPaths, CSS selectors). The current values are placeholders.
# -----------------------------------------------------------------------------

# Login page selectors (replace these)
USERNAME_INPUT = (By.ID, "login-username")  # Replace with actual username input selector
PASSWORD_INPUT = (By.ID, "login-password")  # Replace with actual password input selector
LOGIN_BUTTON = (By.ID, "login-submit")      # Replace with actual login button selector

# Home / search selectors (replace these)
PICKUP_INPUT = (By.ID, "pickup-input")      # Replace with actual pickup input selector
DROPOFF_INPUT = (By.ID, "dropoff-input")    # Replace with actual dropoff input selector
SEARCH_BUTTON = (By.ID, "search-rides")     # Replace with actual search button selector

# Results / vehicle selection selectors (replace these)
VEHICLE_CARD_FIRST = (By.XPATH, "//div[contains(@class,'vehicle-card')][1]")  # Example
VEHICLE_SELECT_BUTTON = (By.CSS_SELECTOR, "button.select-vehicle")           # Replace

# Fare & booking selectors (replace these)
FARE_ESTIMATE = (By.CSS_SELECTOR, "span.fare-estimate")      # Element showing fare
CONFIRM_BUTTON = (By.ID, "confirm-booking")                 # Confirm booking button
BOOKING_ID = (By.CSS_SELECTOR, "span.booking-id")           # Booking ID element
BOOKING_STATUS = (By.CSS_SELECTOR, "span.booking-status")   # Booking status element

# Cancellation selectors (replace these)
CANCEL_BUTTON = (By.CSS_SELECTOR, "button.cancel-booking")  # Cancel button for booking
CANCEL_CONFIRM = (By.CSS_SELECTOR, "button.confirm-cancel")# Confirmation in modal
CANCELLATION_STATUS = (By.CSS_SELECTOR, "span.cancel-status") # Shows cancelled status

# A short helper to wait for visible element
def wait_for_visible(driver, locator, timeout=20):
    return WebDriverWait(driver, timeout).until(EC.visibility_of_element_located(locator))

def wait_for_clickable(driver, locator, timeout=20):
    return WebDriverWait(driver, timeout).until(EC.element_to_be_clickable(locator))

# Helper to take screenshot with timestamp
def take_screenshot(driver, screenshot_dir, name_prefix="screenshot"):
    timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    filename = f"{name_prefix}_{timestamp}.png"
    path = os.path.join(screenshot_dir, filename)
    try:
        driver.save_screenshot(path)
    except Exception:
        # If screenshot fails, at least return the intended path
        pass
    return path

@pytest.mark.smoke
def test_end_to_end_ride_booking_flow(driver, config):
    """
    End-to-end ride booking:
    1) Open home page
    2) Login
    3) Enter pickup & dropoff and search
    4) Select vehicle and verify fare estimate
    5) Confirm booking and verify booking ID & status
    6) Optionally cancel booking and verify cancellation
    """
    base_url = config["base_url"]
    screenshot_dir = config["screenshot_dir"]
    cancel_after_booking = config.get("cancel_after_booking", False)

    try:
        # 1) Open application home page
        driver.get(base_url)
        # Example verification: wait for login form or a known element on home
        # Replace LOGIN_BUTTON locator if the home page shows login link/button
        wait_for_visible(driver, LOGIN_BUTTON, timeout=20)
        assert base_url in driver.current_url or driver.title, "Home page did not load as expected"

        # 2) Login with provided credentials
        wait_for_visible(driver, USERNAME_INPUT, timeout=20).clear()
        driver.find_element(*USERNAME_INPUT).send_keys(config["username"])
        driver.find_element(*PASSWORD_INPUT).clear()
        driver.find_element(*PASSWORD_INPUT).send_keys(config["password"])
        wait_for_clickable(driver, LOGIN_BUTTON, timeout=15).click()

        # Wait for an element that indicates successful login (e.g., user profile, dashboard)
        # Replace PICKUP_INPUT used below if login redirects to search directly
        wait_for_visible(driver, PICKUP_INPUT, timeout=20)

        # 3) Enter pickup and dropoff locations and search for rides
        pickup = "123 Main Street"   # Replace with test data as needed
        dropoff = "456 Park Avenue"  # Replace with test data as needed

        pickup_el = wait_for_visible(driver, PICKUP_INPUT, timeout=15)
        pickup_el.clear()
        pickup_el.send_keys(pickup)

        dropoff_el = wait_for_visible(driver, DROPOFF_INPUT, timeout=15)
        dropoff_el.clear()
        dropoff_el.send_keys(dropoff)

        wait_for_clickable(driver, SEARCH_BUTTON, timeout=15).click()

        # 4) Select a vehicle and verify fare estimate is displayed
        # Wait for results to appear; replace VEHICLE_CARD_FIRST with proper result locator
        first_vehicle = wait_for_clickable(driver, VEHICLE_CARD_FIRST, timeout=20)
        # Optionally click to expand details
        first_vehicle.click()

        # If selecting requires a button inside the card:
        # wait_for_clickable(driver, VEHICLE_SELECT_BUTTON, timeout=10).click()

        # Wait for fare estimate to be visible
        fare_el = wait_for_visible(driver, FARE_ESTIMATE, timeout=20)
        fare_text = fare_el.text.strip()
        assert fare_text, f"Fare estimate not displayed or empty (found: '{fare_text}')"

        # Optionally assert fare format (e.g., starts with currency symbol)
        # Adjust regex/assert depending on app's format
        assert any(ch.isdigit() for ch in fare_text), "Fare estimate does not contain digits"

        # 5) Confirm booking and verify booking confirmation page/modal shows booking ID and status
        wait_for_clickable(driver, CONFIRM_BUTTON, timeout=15).click()

        # Wait for booking confirmation page/modal
        booking_id_el = wait_for_visible(driver, BOOKING_ID, timeout=20)
        booking_status_el = wait_for_visible(driver, BOOKING_STATUS, timeout=20)

        booking_id = booking_id_el.text.strip()
        booking_status = booking_status_el.text.strip().lower()

        assert booking_id, "Booking ID not found in confirmation"
        assert booking_status in ("confirmed", "booked", "pending", "accepted"), (
            f"Unexpected booking status: '{booking_status}'. Adjust expected statuses as needed."
        )

        # Optionally cancel booking
        if cancel_after_booking:
            # Click cancel button, confirm cancel in modal, and verify cancellation status
            wait_for_clickable(driver, CANCEL_BUTTON, timeout=15).click()
            # Confirm cancellation if a modal confirms it
            try:
                wait_for_clickable(driver, CANCEL_CONFIRM, timeout=10).click()
            except Exception:
                # If no confirmation required, that's fine
                pass

            # Verify cancellation status
            cancel_status_el = wait_for_visible(driver, CANCELLATION_STATUS, timeout=20)
            cancel_status = cancel_status_el.text.strip().lower()
            assert "cancel" in cancel_status or "cancelled" in cancel_status or "canceled" in cancel_status, (
                f"Cancellation did not complete as expected. Found status: '{cancel_status}'"
            )

    except Exception as e:
        # Take screenshot on failure and re-raise to surface test failure
        screenshot_path = take_screenshot(driver, screenshot_dir, name_prefix="failure")
        # Provide some diagnostic logging; in CI, ensure logs are captured
        print("Test failed. Screenshot saved to:", screenshot_path)
        print("Exception trace:")
        traceback.print_exc()
        raise
    else:
        # On success, optionally save a screenshot for records
        success_path = take_screenshot(driver, screenshot_dir, name_prefix="success")
        print("Test passed. Success screenshot saved to:", success_path)
```

How to run
- Basic run (uses defaults defined in conftest):
  - pytest -q
- Provide real URL and credentials and run in headed mode:
  - pytest -q --base-url "https://your-real-app.url" --username "realuser" --password "realpass"
- Run headless:
  - pytest -q --base-url "https://your-real-app.url" --username "realuser" --password "realpass" --headless
- Toggle cancellation: set config["cancel_after_booking"] = True in conftest.py or extend CLI arguments to control this.

Notes and actions you must take
- Replace the dummy base URL (default is https://example-rides-app.test) with your application's real URL (pass via --base-url or edit default).
- Replace all placeholder selectors (IDs, XPaths, CSS selectors) at the top of tests/test_ride_booking.py with selectors from your app. Comments indicate where.
- Adjust expected booking status strings and fare format assertions to match your app's actual behavior.
- Add more robust test data (addresses, location autocomplete handling, etc.) depending on how the app requires pickup/drop input.
- Consider adding more granular waits or action sequences if the app uses complex JavaScript (e.g., choose suggestion from autocomplete list, wait for animations, etc.)

This code is intended as a ready-to-customize template for end-to-end ride booking tests with pytest + Selenium. If you want, I can adapt it to the exact selectors/flows of your target application — provide the app HTML snippets or selector names and I will update the script.