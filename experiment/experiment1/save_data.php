<?php
if (isset($_POST['filename']) && isset($_POST['csvdata'])) {
    
    // The directory where data will be saved
    $dir = 'data';
    
    // Create the directory if it doesn't exist
    if (!is_dir($dir)) {
        mkdir($dir, 0777, true);
    }

    $filename = $dir . "/" . basename($_POST['filename']);
    $data = $_POST['csvdata'];
    
    // Write data to file
    if (file_put_contents($filename, $data) !== false) {
        echo "Success: Data saved.";
    } else {
        http_response_code(500);
        echo "Error: Failed to write file.";
    }
} else {
    http_response_code(400);
    echo "Error: Missing filename or csvdata parameters.";
}
?>