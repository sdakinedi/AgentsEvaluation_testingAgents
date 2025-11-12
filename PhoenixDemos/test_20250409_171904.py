import unittest
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC

class RideBookingTest(unittest.TestCase):
    def setUp(self):
        self.driver = webdriver.Chrome()
        self.driver.get("http://yourwebsite.com")

    def test_ride_booking_process(self):
        # Find and click on the Book Ride button
        book_ride_button = self.driver.find_element(By.ID, "book_ride_button")
        book_ride_button.click()

        # Enter passenger details
        name_input = self.driver.find_element(By.ID, "name_input")
        name_input.send_keys("John Doe")
        destination_input = self.driver.find_element(By.ID, "destination_input")
        destination_input.send_keys("Central Park")

        # Click on confirm booking button
        confirm_booking_button = self.driver.find_element(By.ID, "confirm_booking_button")
        confirm_booking_button.click()

        # Wait for the booking confirmation message
        WebDriverWait(self.driver, 10).until(
            EC.visibility_of_element_located((By.ID, "booking_confirmation_message"))
        )

        # Check if booking confirmation message is displayed
        booking_confirmation_message = self.driver.find_element(By.ID, "booking_confirmation_message")
        self.assertTrue(booking_confirmation_message.is_displayed(), "Booking confirmation message not displayed")

    def tearDown(self):
        self.driver.quit()

if __name__ == "__main__":
    unittest.main()